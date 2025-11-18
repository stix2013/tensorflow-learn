# xLSTM TensorFlow Implementation Guide

## Overview

xLSTM (Extended Long Short-Term Memory) is a modern recurrent neural network architecture that enhances traditional LSTM with exponential gating and matrix memory structures. This implementation provides TensorFlow-compatible layers for building xLSTM models.

## Key Innovations

### 1. Exponential Gating
Traditional LSTM uses sigmoid gates that squash values to [0,1], limiting the model's ability to make sharp decisions. xLSTM introduces exponential gates:

```python
# Traditional LSTM
gate = sigmoid(x)  # Range: [0, 1]

# xLSTM
exp_gate = exp(softplus(x))  # Range: [1, ∞)
```

This allows for:
- **Sharper memory updates**: Gates can have much larger values
- **Better gradient flow**: Less saturation compared to sigmoid
- **Dynamic memory revision**: More aggressive memory modifications

### 2. Scalar LSTM (sLSTM)
The sLSTM enhances traditional LSTM with:
- **Exponential gating**: Replaces sigmoid with exponential functions
- **Memory mixing**: Information can flow between different heads
- **Improved stability**: Normalizer states prevent gradient explosion

```python
# Usage
slstm = SLSTMLayer(units=256, num_heads=8, dropout_rate=0.1)
outputs, (hidden, cell) = slstm(inputs, training=True)
```

### 3. Matrix LSTM (mLSTM)
The mLSTM introduces matrix memory for:
- **Enhanced storage capacity**: 2D memory instead of 1D vectors
- **Outer product updates**: Efficient memory modifications
- **Full parallelizability**: Better suited for modern hardware

```python
# Usage
mlstm = MLSTMLayer(units=256, memory_dim=64, dropout_rate=0.1)
outputs, memory_matrix = mlstm(inputs, training=True)
```

## Architecture Components

### Core Layers

1. **ExponentialGate**: Implements exponential gating mechanism
2. **NormalizerState**: Stabilizes gate values during training
3. **SLSTMLayer**: Scalar LSTM with exponential gating
4. **MLSTMLayer**: Matrix LSTM with matrix memory
5. **xLSTMBlock**: Complete block with residual connections
6. **xLSTMModel**: Full model with configurable block ratios

### Block Architecture

Each xLSTM block follows this structure:
```
Input → LayerNorm → LSTM Layer → Residual → LayerNorm → FeedForward → Residual → Output
```

## Usage Examples

### Basic Usage

```python
import tensorflow as tf
from xlstm_components import xLSTMModel

# Create model
model = xLSTMModel(
    vocab_size=10000,
    embed_dim=512,
    num_blocks=6,
    lstm_ratio=(3, 3),  # 3 sLSTM blocks, 3 mLSTM blocks
    units=512,
    num_heads=8,
    memory_dim=64,
    dropout_rate=0.1
)

# Compile and train
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(train_dataset, epochs=10)
```

### Custom Configurations

#### sLSTM-Only Model
```python
model = xLSTMModel(
    vocab_size=5000,
    embed_dim=256,
    num_blocks=4,
    lstm_ratio=(4, 0),  # Only sLSTM blocks
    units=256,
    num_heads=4
)
```

#### mLSTM-Only Model
```python
model = xLSTMModel(
    vocab_size=5000,
    embed_dim=256,
    num_blocks=4,
    lstm_ratio=(0, 4),  # Only mLSTM blocks
    units=256,
    memory_dim=32
)
```

### Individual Components

#### Using sLSTM Layer Directly
```python
from xlstm_components import SLSTMLayer

# Create sLSTM layer
slstm = SLSTMLayer(units=128, num_heads=4)

# Process sequential data
inputs = tf.random.normal((32, 50, 64))  # [batch, time, features]
outputs, (hidden, cell) = slstm(inputs)
print(f"Output shape: {outputs.shape}")  # [32, 50, 128]
```

#### Using mLSTM Layer Directly
```python
from xlstm_components import MLSTMLayer

# Create mLSTM layer
mlstm = MLSTMLayer(units=128, memory_dim=32)

# Process sequential data
inputs = tf.random.normal((32, 50, 64))
outputs, memory_matrix = mlstm(inputs)
print(f"Output shape: {outputs.shape}")  # [32, 50, 128]
print(f"Memory matrix shape: {memory_matrix.shape}")  # [32, 32, 32]
```

## Performance Considerations

### Memory Efficiency
- sLSTM: Lower memory footprint, sequential processing
- mLSTM: Higher memory usage, parallelizable computation
- Mixed models balance memory usage and parallelism

### Training Stability
- Use gradient clipping for large models
- Adjust dropout rates based on dataset size
- Consider learning rate scheduling for better convergence

### Hardware Optimization
- mLSTM blocks benefit from GPU acceleration
- Mixed precision training can reduce memory usage
- Batch size affects both sLSTM and mLSTM differently

## Advanced Features

### Custom Block Ratios
The `lstm_ratio` parameter controls the mix of sLSTM and mLSTM blocks:

- `(1, 0)`: Pure sLSTM model
- `(0, 1)`: Pure mLSTM model  
- `(1, 1)`: Alternating sLSTM and mLSTM blocks
- `(2, 1)`: Two sLSTM blocks followed by one mLSTM block

### Attention Masking
Support for attention masks in sequence-to-sequence tasks:

```python
# Create attention mask
mask = tf.sequence_mask(sequence_lengths, maxlen=max_length)

# Use in model
outputs = model(inputs, mask=mask, training=True)
```

### Gradient Clipping
For stable training of large models:

```python
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4, clipnorm=1.0)
model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy')
```

## Comparison with Traditional LSTM

| Feature | Traditional LSTM | xLSTM |
|---------|------------------|-------|
| Gating | Sigmoid [0,1] | Exponential [1,∞) |
| Memory | 1D vector | 1D (sLSTM) or 2D matrix (mLSTM) |
| Parallelization | Sequential | Partial (sLSTM) or Full (mLSTM) |
| Memory Capacity | Limited | Enhanced (especially mLSTM) |
| Gradient Flow | Can vanish | Improved with exponential gates |

## Best Practices

### Model Configuration
1. **Start small**: Begin with fewer blocks and smaller dimensions
2. **Balance ratios**: Experiment with different sLSTM:mLSTM ratios
3. **Consider task**: Language modeling vs. time series may need different configs

### Training
1. **Learning rate**: Start with 1e-4, adjust based on convergence
2. **Batch size**: Larger batches work better for mLSTM blocks
3. **Sequence length**: xLSTM handles long sequences better than traditional LSTM

### Evaluation
1. **Perplexity**: Standard metric for language modeling
2. **Sequence extrapolation**: Test on longer sequences than training
3. **Memory usage**: Monitor GPU memory, especially with mLSTM

## Troubleshooting

### Common Issues

1. **Gradient explosion**: Reduce learning rate or add gradient clipping
2. **Memory overflow**: Reduce batch size or use more sLSTM blocks
3. **Slow convergence**: Check learning rate and model initialization
4. **Overfitting**: Increase dropout or reduce model size

### Performance Tips

1. **Mixed precision**: Use `tf.keras.mixed_precision` for large models
2. **XLA compilation**: Enable `@tf.function(jit_compile=True)` for speed
3. **Data pipeline**: Use `tf.data` for efficient data loading
4. **Model distribution**: Use `tf.distribute` for multi-GPU training

## Future Enhancements

Potential improvements to this implementation:
- Flash Attention integration for mLSTM
- Quantization support for inference
- ONNX export compatibility
- TFLite optimization for mobile deployment

## References

- Original Paper: "xLSTM: Extended Long Short-Term Memory" by Beck et al. (2024)
- Official Implementation: https://github.com/NX-AI/xlstm
- TensorFlow Documentation: https://www.tensorflow.org/guide

## License

This implementation follows the Apache 2.0 license, consistent with the original xLSTM repository.