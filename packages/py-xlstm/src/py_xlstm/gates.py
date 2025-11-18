"""
xLSTM TensorFlow Implementation
Core components for sLSTM and mLSTM cells

Based on the paper: "xLSTM: Extended Long Short-Term Memory"
by Maximilian Beck et al. (2024)
"""

import tensorflow as tf
import numpy as np
from typing import Optional, Tuple, List


class ExponentialGate(tf.keras.layers.Layer):
    """
    Exponential gating mechanism for xLSTM.
    Replaces traditional sigmoid gates with exponential functions.
    """
    
    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        
    def build(self, input_shape):
        # Gate projections
        self.input_proj = tf.keras.layers.Dense(
            self.units, use_bias=True, name='input_projection'
        )
        self.forget_proj = tf.keras.layers.Dense(
            self.units, use_bias=True, name='forget_projection'
        )
        super().build(input_shape)
    
    def call(self, inputs: tf.Tensor, training: Optional[bool] = None) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Compute exponential gates for input and forget operations.
        
        Args:
            inputs: Input tensor [batch_size, input_dim]
            training: Training mode flag
            
        Returns:
            Tuple of (input_gate, forget_gate) tensors
        """
        # Compute raw gate values
        input_gate_raw = self.input_proj(inputs)
        forget_gate_raw = self.forget_proj(inputs)
        
        # Apply exponential gating with stabilization
        # Use log(1 + exp(x)) for numerical stability
        input_gate = tf.nn.softplus(input_gate_raw)
        forget_gate = tf.nn.softplus(forget_gate_raw)
        
        return input_gate, forget_gate


class NormalizerState(tf.keras.layers.Layer):
    """
    Normalizer state for stabilizing exponential gates.
    Maintains running statistics to prevent gradient explosion.
    """
    
    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        
    def build(self, input_shape):
        self.norm_factor = self.add_weight(
            name='norm_factor',
            shape=(self.units,),
            initializer='ones',
            trainable=True
        )
        super().build(input_shape)
    
    def call(self, gate_values: tf.Tensor, training: Optional[bool] = None) -> tf.Tensor:
        """
        Normalize gate values to maintain stability.
        
        Args:
            gate_values: Gate tensor to normalize
            training: Training mode flag
            
        Returns:
            Normalized gate values
        """
        # Apply normalization factor
        normalized = gate_values * self.norm_factor
        
        # Clip extreme values for numerical stability
        normalized = tf.clip_by_value(normalized, -10.0, 10.0)
        
        return normalized


class SLSTMLayer(tf.keras.layers.Layer):
    """
    Scalar LSTM (sLSTM) implementation with exponential gating.
    
    The sLSTM enhances traditional LSTM with:
    - Exponential gating mechanisms
    - Memory mixing within heads
    - Improved gradient flow
    """
    
    def __init__(self, 
                 units: int, 
                 num_heads: int = 1,
                 dropout_rate: float = 0.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        
        # Calculate units per head
        assert units % num_heads == 0, "units must be divisible by num_heads"
        self.units_per_head = units // num_heads
        
    def build(self, input_shape):
        input_dim = input_shape[-1]
        
        # Exponential gates
        self.exp_gates = ExponentialGate(self.units)
        
        # Normalizer states
        self.input_norm = NormalizerState(self.units)
        self.forget_norm = NormalizerState(self.units)
        
        # Input transformations
        self.input_proj = tf.keras.layers.Dense(
            self.units * 4,  # i, f, o, g gates
            use_bias=True,
            name='input_projection'
        )
        
        # Output projection
        self.output_proj = tf.keras.layers.Dense(
            self.units,
            use_bias=True,
            name='output_projection'
        )
        
        # Dropout for regularization
        if self.dropout_rate > 0:
            self.dropout = tf.keras.layers.Dropout(self.dropout_rate)
        
        super().build(input_shape)
    
    def call(self, 
             inputs: tf.Tensor, 
             initial_state: Optional[Tuple[tf.Tensor, tf.Tensor]] = None,
             training: Optional[bool] = None) -> Tuple[tf.Tensor, Tuple[tf.Tensor, tf.Tensor]]:
        """
        Forward pass through sLSTM layer.
        
        Args:
            inputs: Input tensor [batch_size, time_steps, input_dim]
            initial_state: Tuple of (hidden_state, cell_state)
            training: Training mode flag
            
        Returns:
            Tuple of (outputs, final_state)
        """
        batch_size = tf.shape(inputs)[0]
        time_steps = tf.shape(inputs)[1]
        
        # Initialize states
        if initial_state is None:
            hidden_state = tf.zeros((batch_size, self.units))
            cell_state = tf.zeros((batch_size, self.units))
        else:
            hidden_state, cell_state = initial_state
        
        outputs = []
        
        for t in range(time_steps):
            # Current input
            x_t = inputs[:, t, :]
            
            # Concatenate input and previous hidden state
            lstm_input = tf.concat([x_t, hidden_state], axis=-1)
            
            # Compute exponential gates
            exp_input_gate, exp_forget_gate = self.exp_gates(lstm_input, training=training)
            
            # Normalize gates
            exp_input_gate = self.input_norm(exp_input_gate, training=training)
            exp_forget_gate = self.forget_norm(exp_forget_gate, training=training)
            
            # Compute traditional LSTM gates
            gates = self.input_proj(lstm_input)
            i_t, f_t, o_t, g_t = tf.split(gates, 4, axis=-1)
            
            # Apply activations
            i_t = tf.sigmoid(i_t)
            f_t = tf.sigmoid(f_t)
            o_t = tf.sigmoid(o_t)
            g_t = tf.tanh(g_t)
            
            # Combine with exponential gates (memory mixing)
            combined_forget = f_t * tf.exp(-exp_forget_gate)
            combined_input = i_t * tf.exp(exp_input_gate)
            
            # Update cell state
            cell_state = combined_forget * cell_state + combined_input * g_t
            
            # Update hidden state
            hidden_state = o_t * tf.tanh(cell_state)
            
            # Apply dropout if training
            if self.dropout_rate > 0 and training:
                hidden_state = self.dropout(hidden_state, training=training)
            
            outputs.append(hidden_state)
        
        # Stack outputs
        output_sequence = tf.stack(outputs, axis=1)
        
        return output_sequence, (hidden_state, cell_state)


class MLSTMLayer(tf.keras.layers.Layer):
    """
    Matrix LSTM (mLSTM) implementation with matrix memory.
    
    The mLSTM introduces:
    - Matrix memory for enhanced storage capacity
    - Outer product updates
    - Full parallelizability
    """
    
    def __init__(self, 
                 units: int, 
                 memory_dim: int = 64,
                 dropout_rate: float = 0.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.memory_dim = memory_dim
        self.dropout_rate = dropout_rate
        
    def build(self, input_shape):
        input_dim = input_shape[-1]
        
        # Key, Query, Value projections for matrix memory
        self.key_proj = tf.keras.layers.Dense(
            self.memory_dim,
            use_bias=True,
            name='key_projection'
        )
        
        self.query_proj = tf.keras.layers.Dense(
            self.memory_dim,
            use_bias=True,
            name='query_projection'
        )
        
        self.value_proj = tf.keras.layers.Dense(
            self.memory_dim,
            use_bias=True,
            name='value_projection'
        )
        
        # Exponential gates
        self.exp_gates = ExponentialGate(self.units)
        
        # Output projection
        self.output_proj = tf.keras.layers.Dense(
            self.units,
            use_bias=True,
            name='output_projection'
        )
        
        # Dropout for regularization
        if self.dropout_rate > 0:
            self.dropout = tf.keras.layers.Dropout(self.dropout_rate)
        
        super().build(input_shape)
    
    def call(self, 
             inputs: tf.Tensor, 
             initial_state: Optional[tf.Tensor] = None,
             training: Optional[bool] = None) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Forward pass through mLSTM layer.
        
        Args:
            inputs: Input tensor [batch_size, time_steps, input_dim]
            initial_state: Initial matrix memory state
            training: Training mode flag
            
        Returns:
            Tuple of (outputs, final_memory_state)
        """
        batch_size = tf.shape(inputs)[0]
        time_steps = tf.shape(inputs)[1]
        
        # Initialize matrix memory
        if initial_state is None:
            memory_matrix = tf.zeros((batch_size, self.memory_dim, self.memory_dim))
        else:
            memory_matrix = initial_state
        
        outputs = []
        
        for t in range(time_steps):
            # Current input
            x_t = inputs[:, t, :]
            
            # Compute key, query, value
            key = self.key_proj(x_t)      # [batch_size, memory_dim]
            query = self.query_proj(x_t)  # [batch_size, memory_dim]
            value = self.value_proj(x_t)  # [batch_size, memory_dim]
            
            # Compute exponential gates
            gate_input = tf.concat([x_t, tf.reshape(memory_matrix, (batch_size, -1))], axis=-1)
            exp_input_gate, exp_forget_gate = self.exp_gates(gate_input, training=training)
            
            # Outer product update for memory matrix
            key_value_outer = tf.einsum('bi,bj->bij', key, value)
            
            # Update memory matrix
            forget_factor = tf.exp(-exp_forget_gate[:, None, None])
            input_factor = tf.exp(exp_input_gate[:, None, None])
            
            memory_matrix = forget_factor * memory_matrix + input_factor * key_value_outer
            
            # Query memory for output
            output = tf.einsum('bi,bij->bj', query, memory_matrix)
            
            # Project to final output dimension
            output = self.output_proj(output)
            
            # Apply dropout if training
            if self.dropout_rate > 0 and training:
                output = self.dropout(output, training=training)
            
            outputs.append(output)
        
        # Stack outputs
        output_sequence = tf.stack(outputs, axis=1)
        
        return output_sequence, memory_matrix


class xLSTMBlock(tf.keras.layers.Layer):
    """
    Complete xLSTM block that can use either sLSTM or mLSTM.
    
    Architecture:
    - Layer normalization
    - LSTM layer (sLSTM or mLSTM)
    - Residual connection
    - Feed-forward network
    """
    
    def __init__(self,
                 units: int,
                 lstm_type: str = 'slstm',  # 'slstm' or 'mlstm'
                 num_heads: int = 1,
                 memory_dim: int = 64,
                 dropout_rate: float = 0.1,
                 ff_multiplier: int = 4,
                 **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.lstm_type = lstm_type
        self.num_heads = num_heads
        self.memory_dim = memory_dim
        self.dropout_rate = dropout_rate
        self.ff_multiplier = ff_multiplier
        
    def build(self, input_shape):
        # Layer normalization
        self.layer_norm1 = tf.keras.layers.LayerNormalization()
        self.layer_norm2 = tf.keras.layers.LayerNormalization()
        
        # LSTM layer
        if self.lstm_type == 'slstm':
            self.lstm_layer = SLSTMLayer(
                units=self.units,
                num_heads=self.num_heads,
                dropout_rate=self.dropout_rate
            )
        elif self.lstm_type == 'mlstm':
            self.lstm_layer = MLSTMLayer(
                units=self.units,
                memory_dim=self.memory_dim,
                dropout_rate=self.dropout_rate
            )
        else:
            raise ValueError(f"Unknown lstm_type: {self.lstm_type}")
        
        # Feed-forward network
        self.ff_network = tf.keras.Sequential([
            tf.keras.layers.Dense(self.units * self.ff_multiplier, activation='gelu'),
            tf.keras.layers.Dropout(self.dropout_rate),
            tf.keras.layers.Dense(self.units),
            tf.keras.layers.Dropout(self.dropout_rate)
        ])
        
        super().build(input_shape)
    
    def call(self, 
             inputs: tf.Tensor, 
             training: Optional[bool] = None,
             mask: Optional[tf.Tensor] = None) -> tf.Tensor:
        """
        Forward pass through xLSTM block.
        
        Args:
            inputs: Input tensor [batch_size, time_steps, input_dim]
            training: Training mode flag
            mask: Attention mask (optional)
            
        Returns:
            Output tensor
        """
        # Pre-norm architecture
        normed_inputs = self.layer_norm1(inputs)
        
        # LSTM layer
        lstm_outputs, _ = self.lstm_layer(
            normed_inputs, 
            training=training
        )
        
        # Residual connection
        residual = inputs + lstm_outputs
        
        # Feed-forward network
        ff_output = self.layer_norm2(residual)
        ff_output = self.ff_network(ff_output, training=training)
        
        # Final residual connection
        output = residual + ff_output
        
        return output


class xLSTMModel(tf.keras.Model):
    """
    Complete xLSTM model with multiple xLSTM blocks.
    
    Can be configured with different ratios of sLSTM and mLSTM blocks.
    """
    
    def __init__(self,
                 vocab_size: int,
                 embed_dim: int = 512,
                 num_blocks: int = 6,
                 lstm_ratio: Tuple[int, int] = (1, 1),  # (sLSTM_blocks, mLSTM_blocks)
                 units: int = 512,
                 num_heads: int = 8,
                 memory_dim: int = 64,
                 dropout_rate: float = 0.1,
                 max_sequence_length: int = 2048,
                 **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_blocks = num_blocks
        self.lstm_ratio = lstm_ratio
        self.units = units
        self.num_heads = num_heads
        self.memory_dim = memory_dim
        self.dropout_rate = dropout_rate
        self.max_sequence_length = max_sequence_length
        
        # Token embedding
        self.token_embedding = tf.keras.layers.Embedding(
            vocab_size, embed_dim
        )
        
        # Position embedding (learnable)
        self.position_embedding = tf.keras.layers.Embedding(
            max_sequence_length, embed_dim
        )
        
        # Dropout for embeddings
        self.embedding_dropout = tf.keras.layers.Dropout(dropout_rate)
        
        # xLSTM blocks
        self.blocks = []
        s_blocks, m_blocks = lstm_ratio
        
        for i in range(num_blocks):
            # Alternate between sLSTM and mLSTM based on ratio
            if (i % (s_blocks + m_blocks)) < s_blocks:
                lstm_type = 'slstm'
            else:
                lstm_type = 'mlstm'
            
            block = xLSTMBlock(
                units=units,
                lstm_type=lstm_type,
                num_heads=num_heads,
                memory_dim=memory_dim,
                dropout_rate=dropout_rate
            )
            self.blocks.append(block)
        
        # Final layer norm
        self.final_layer_norm = tf.keras.layers.LayerNormalization()
        
        # Output projection
        self.output_proj = tf.keras.layers.Dense(vocab_size)
        
    def call(self, 
             inputs: tf.Tensor, 
             training: Optional[bool] = None,
             mask: Optional[tf.Tensor] = None) -> tf.Tensor:
        """
        Forward pass through xLSTM model.
        
        Args:
            inputs: Input token IDs [batch_size, sequence_length]
            training: Training mode flag
            mask: Attention mask (optional)
            
        Returns:
            Logits tensor [batch_size, sequence_length, vocab_size]
        """
        batch_size = tf.shape(inputs)[0]
        sequence_length = tf.shape(inputs)[1]
        
        # Token embedding
        x = self.token_embedding(inputs)
        
        # Position embedding
        positions = tf.range(sequence_length)[None, :]
        pos_embed = self.position_embedding(positions)
        
        # Combine embeddings
        x = x + pos_embed
        x = self.embedding_dropout(x, training=training)
        
        # Pass through xLSTM blocks
        for block in self.blocks:
            x = block(x, training=training)
        
        # Final layer norm
        x = self.final_layer_norm(x)
        
        # Output projection
        logits = self.output_proj(x)
        
        return logits
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'vocab_size': self.vocab_size,
            'embed_dim': self.embed_dim,
            'num_blocks': self.num_blocks,
            'lstm_ratio': self.lstm_ratio,
            'units': self.units,
            'num_heads': self.num_heads,
            'memory_dim': self.memory_dim,
            'dropout_rate': self.dropout_rate,
            'max_sequence_length': self.max_sequence_length
        })
        return config
