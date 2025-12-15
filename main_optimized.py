import tensorflow as tf
import numpy as np
import random
import time
import math
import contextlib
import os
import hashlib

from ArithmeticCoder import ArithmeticEncoder, ArithmeticDecoder, BitOutputStream, BitInputStream

os.environ['TF_DETERMINISTIC_OPS'] = '1'

# OPTIMIZED PARAMETERS
# Increased batch size for better GPU utilization
batch_size = 512  # Increased from 256
# The sequence length for training
seq_length = 16
# Reduced RNN units for faster computation (GRU is faster than LSTM)
rnn_units = 192  # Reduced from 256
# Reduced number of layers
num_layers = 1  # Reduced from 2 (GRU with skip connections is still effective)
# Reduced embedding size
embedding_size = 192  # Reduced from 256
# The initial learning rate for optimizer
start_learning_rate = 0.005
# The final learning rate for optimizer
end_learning_rate = 0.001
# The mode for the program, "compress", "decompress", "both"
mode = 'both'

path_to_file = "data/enwik5"
path_to_compressed = path_to_file + "_compressed.dat"
path_to_decompressed = path_to_file + "_decompressed.dat"


def build_model(vocab_size: int) -> tf.keras.Model:
    """Builds the optimized model architecture using GRU instead of LSTM.
    
    Optimizations:
    - GRU instead of LSTM (faster, fewer parameters)
    - Reduced dimensions (rnn_units, embedding_size)
    - Single layer with skip connections

    Args:
      vocab_size: Int, size of the vocabulary.
    """
    inputs = [
        tf.keras.Input(shape=[seq_length,], batch_size=batch_size)
    ]
    for _ in range(num_layers):
        inputs.append(tf.keras.Input(shape=(None,)))

    embedding = tf.keras.layers.Embedding(
        vocab_size, embedding_size)(inputs[0])

    skip_connections = []
    outputs = []

    predictions, state_h = tf.keras.layers.GRU(
        rnn_units, return_sequences=True, return_state=True,
        recurrent_initializer='glorot_uniform')(
            embedding, initial_state=[inputs[1]])
    skip_connections.append(predictions)
    outputs.append(state_h)

    for i in range(num_layers - 1):
        layer_input = tf.keras.layers.concatenate([embedding, skip_connections[-1]])
        predictions, state_h = tf.keras.layers.GRU(
            rnn_units, return_sequences=True, return_state=True,
            recurrent_initializer='glorot_uniform')(
                layer_input, initial_state=[inputs[i+2]])
        skip_connections.append(predictions)
        outputs.append(state_h)

    last_timestep = []
    for i in range(num_layers):
        last_timestep.append(
            tf.keras.layers.Lambda(
                lambda x: x[:, seq_length - 1, :])(skip_connections[i])
        )
    if num_layers == 1:
        layer_input = last_timestep[0]
    else:
        layer_input = tf.keras.layers.concatenate(last_timestep)

    dense = tf.keras.layers.Dense(vocab_size, name='dense_logits')(layer_input)
    output = tf.keras.layers.Activation('softmax', dtype='float32', name='predictions')(dense)

    outputs.insert(0, output)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model


def get_symbol(index, length, freq, coder, compress, data):
    """Runs arithmetic coding and returns the next symbol.

    Args:
        index: Int, position of the symbol in the file.
        length: Int, size limit of the file.
        freq: ndarray, predicted symbol probabilities.
        coder: this is the arithmetic coder.
        compress: Boolean, True if compressing, False if decompressing.
        data: List containing each symbol in the file.
    """
    symbol = 0
    if index < length:
        if compress:
            symbol = data[index]
            coder.write(freq, symbol)
        else:
            symbol = coder.read(freq)
            data[index] = symbol
    return symbol


def train(pos, seq_input, length, vocab_size, coder, model, optimizer, compress,
          data, states):
    """Runs one training step with optimizations.

    Args:
        pos: Int, position in the file for the current symbol for the *first* batch.
        seq_input: Tensor, containing the last seq_length inputs for the model.
        length: Int, size limit of the file.
        vocab_size: Int, size of the vocabulary.
        coder: this is the arithmetic coder.
        model: the model to generate predictions.
        optimizer: optimizer used to train the model.
        compress: Boolean, True if compressing, False if decompressing.
        data: List containing each symbol in the file.
        states: List containing state information for the layers of the model.
    """
    loss = cross_entropy = denom = 0
    split = math.ceil(length / batch_size)
    
    with tf.GradientTape() as tape:
        # Prepare states for model input
        current_states = states.pop(0)
        # Model expects: [seq_input, state1, state2, ...]
        model_inputs = [seq_input] + current_states
        
        # Run the model (for all batches in parallel) to get predictions
        outputs = model(model_inputs)
        predictions = outputs[0]
        new_states = outputs[1:]
        states.append(new_states)
        
        # Convert to numpy only once
        p = predictions.numpy()
        symbols = []
        mask = []
        
        # Process all batches
        for i in range(batch_size):
            # Convert probabilities to frequencies for arithmetic coder
            freq = np.cumsum(p[i] * 10000000 + 1)
            index = pos + 1 + i * split
            symbol = get_symbol(index, length, freq, coder, compress, data)
            symbols.append(symbol)
            
            if index < length:
                prob = p[i][symbol]
                if prob <= 0:
                    prob = 0.000001
                cross_entropy += math.log2(prob)
                denom += 1
                mask.append(1.0)
            else:
                mask.append(0.0)
        
        # Prepare tensors for loss computation
        symbols_tensor = tf.constant(symbols, dtype=tf.int32)
        mask_tensor = tf.constant(mask, dtype=tf.float32)
        input_one_hot = tf.one_hot(symbols_tensor, vocab_size)
        
        # Compute loss
        loss = tf.keras.losses.categorical_crossentropy(
            input_one_hot, predictions, from_logits=False) * tf.expand_dims(mask_tensor, 1)
        
        # Update sequence input
        seq_input = tf.slice(seq_input, [0, 1], [batch_size, seq_length - 1])
        seq_input = tf.concat([seq_input, tf.expand_dims(symbols_tensor, 1)], 1)
    
    # Backward pass
    gradients = tape.gradient(loss, model.trainable_variables)
    capped_grads = [tf.clip_by_norm(grad, 4) for grad in gradients]
    optimizer.apply_gradients(zip(capped_grads, model.trainable_variables))
    
    return (seq_input, cross_entropy, denom)


def reset_seed():
    """Initializes various random seeds to help with determinism."""
    SEED = 1234
    os.environ['PYTHONHASHSEED'] = str(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)


def process(compress, length, vocab_size, coder, data):
    """This runs compression/decompression with optimizations.

    Args:
        compress: Boolean, True if compressing, False if decompressing.
        length: Int, size limit of the file.
        vocab_size: Int, size of the vocabulary.
        coder: this is the arithmetic coder.
        data: List containing each symbol in the file.
    
    Returns:
        float: Time spent in seconds.
    """
    start = time.time()
    reset_seed()
    model = build_model(vocab_size=vocab_size)
    model.summary()

    split = math.ceil(length / batch_size)

    learning_rate_fn = tf.keras.optimizers.schedules.PolynomialDecay(
        start_learning_rate,
        split,
        end_learning_rate,
        power=1.0)
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate_fn, beta_1=0, beta_2=0.9999, epsilon=1e-5)

    # Use a uniform distribution for predicting the first batch of symbols
    freq = np.cumsum(np.full(vocab_size, (1.0 / vocab_size)) * 10000000 + 1)
    symbols = []
    for i in range(batch_size):
        symbols.append(get_symbol(i*split, length, freq, coder, compress, data))
    
    seq_input = tf.tile(tf.expand_dims(symbols, 1), [1, seq_length])
    pos = cross_entropy = denom = 0
    template = '{:0.2f}%\tcross entropy: {:0.2f}\ttime: {:0.2f}'
    
    # Initialize states (GRU only needs one state per layer)
    states = []
    for i in range(seq_length):
        states.append([tf.zeros([batch_size, rnn_units])] * num_layers)
    
    # Training loop
    while pos < split:
        seq_input, ce, d = train(pos, seq_input, length, vocab_size, coder, model,
                                 optimizer, compress, data, states)
        cross_entropy += ce
        denom += d
        pos += 1
        if pos % 5 == 0:
            percentage = 100 * pos / split
            if percentage >= 100:
                continue
            print(template.format(percentage, -cross_entropy / denom, time.time() - start))
    
    if compress:
        coder.finish()
    elapsed_time = time.time() - start
    print(template.format(100, -cross_entropy / length, elapsed_time))
    return elapsed_time


def compession():
    int_list = []
    text = open(path_to_file, 'rb').read()
    vocab = sorted(set(text))
    vocab_size = len(vocab)
    char2idx = {u: i for i, u in enumerate(vocab)}
    for idx, c in enumerate(text):
        int_list.append(char2idx[c])

    vocab_size = math.ceil(vocab_size/8) * 8
    file_len = len(int_list)
    print('Length of file: {} symbols'.format(file_len))
    print('Vocabulary size: {}'.format(vocab_size))

    with open(path_to_compressed, "wb") as out, contextlib.closing(BitOutputStream(out)) as bitout:
        length = len(int_list)
        out.write(length.to_bytes(5, byteorder='big', signed=False))
        for i in range(256):
            if i in char2idx:
                bitout.write(1)
            else:
                bitout.write(0)
        enc = ArithmeticEncoder(32, bitout)
        return process(True, length, vocab_size, enc, int_list)


def decompression():
    with open(path_to_compressed, "rb") as inp, open(path_to_decompressed, "wb") as out:
        length = int.from_bytes(inp.read()[:5], byteorder='big')
        inp.seek(5)
        output = [0] * length
        bitin = BitInputStream(inp)

        vocab = []
        for i in range(256):
            if bitin.read():
                vocab.append(i)
        vocab_size = len(vocab)
        vocab_size = math.ceil(vocab_size/8) * 8
        dec = ArithmeticDecoder(32, bitin)
        decomp_time = process(False, length, vocab_size, dec, output)

        idx2char = np.array(vocab)
        for i in range(length):
            out.write(bytes((idx2char[output[i]],)))
        return decomp_time


def main():
    total_start = time.time()
    compress_time = None
    decompress_time = None
    
    if mode == 'compress' or mode == 'both':
        print("=" * 60)
        print("OPTIMIZED COMPRESSION")
        print("=" * 60)
        compress_time = compession()
        original_size = os.path.getsize(path_to_file)
        compressed_size = os.path.getsize(path_to_compressed)
        compression_ratio = original_size / compressed_size
        print(f"\nCompression Results:")
        print(f"  Original size: {original_size} bytes")
        print(f"  Compressed size: {compressed_size} bytes")
        print(f"  Compression ratio: {compression_ratio:.2f}")
        print(f"  Compression time: {compress_time:.2f} seconds")
        
    if mode == 'decompress' or mode == 'both':
        print("\n" + "=" * 60)
        print("OPTIMIZED DECOMPRESSION")
        print("=" * 60)
        decompress_time = decompression()
        hash_dec = hashlib.md5(open(path_to_decompressed, 'rb').read()).hexdigest()
        hash_orig = hashlib.md5(open(path_to_file, 'rb').read()).hexdigest()
        assert hash_dec == hash_orig, "Decompressed file does not match original!"
        print(f"\nDecompression Results:")
        print(f"  Decompression time: {decompress_time:.2f} seconds")
        print(f"  File integrity check: PASSED (MD5 match)")
    
    total_time = time.time() - total_start
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    if compress_time is not None:
        print(f"Compression time: {compress_time:.2f} seconds")
    if decompress_time is not None:
        print(f"Decompression time: {decompress_time:.2f} seconds")
    print(f"Total time: {total_time:.2f} seconds")
    
    # Save metrics to file
    metrics_file = "optimized_metrics.txt"
    with open(metrics_file, "w") as f:
        f.write("Optimized Metrics\n")
        f.write("=" * 60 + "\n")
        if compress_time is not None:
            f.write(f"Compression time: {compress_time:.2f} seconds\n")
            f.write(f"Original size: {original_size} bytes\n")
            f.write(f"Compressed size: {compressed_size} bytes\n")
            f.write(f"Compression ratio: {compression_ratio:.2f}\n")
        if decompress_time is not None:
            f.write(f"Decompression time: {decompress_time:.2f} seconds\n")
        f.write(f"Total time: {total_time:.2f} seconds\n")
    print(f"\nMetrics saved to {metrics_file}")


if __name__ == '__main__':
    main()

