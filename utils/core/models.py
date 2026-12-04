import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, Conv2DTranspose, LeakyReLU, Flatten, Dense, Reshape, Activation
from tensorflow.keras.models import Model
import tensorflow.keras.backend as K
import numpy as np
from tensorflow.keras.layers import Input, Conv2D, Conv2DTranspose, LeakyReLU, Flatten, Dense, Reshape, BatchNormalization, Activation
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K
import numpy as np

def build_encoder_bn(input_dim, output_dim, conv_filters, conv_kernel_size, conv_strides):
    n_layers = len(conv_filters)
    
    encoder_input = Input(shape=input_dim, name='encoder_input')
    x = encoder_input

    for i in range(n_layers):
        x = Conv2D(
            filters=conv_filters[i],
            kernel_size=conv_kernel_size[i],
            strides=conv_strides[i],
            padding='same',
            name='encoder_conv_' + str(i)
        )(x)
        x = BatchNormalization(name='encoder_bn_' + str(i))(x)
        x = LeakyReLU()(x)

    shape_before_flattening = K.int_shape(x)[1:]
    
    x = Flatten()(x)
    encoder_output = Dense(output_dim, name='encoder_output')(x)

    return encoder_input, encoder_output, shape_before_flattening, Model(encoder_input, encoder_output, name="Encoder")


def build_decoder_bn(input_dim, shape_before_flattening, conv_filters, conv_kernel_size, conv_strides):
    n_layers = len(conv_filters)
    
    decoder_input = Input(shape=(input_dim,), name='decoder_input')
    
    total_neurons = np.prod(shape_before_flattening)
    x = Dense(total_neurons, name='decoder_dense')(decoder_input)
    x = Reshape(shape_before_flattening)(x)

    for i in range(n_layers):
        x = Conv2DTranspose(
            filters=conv_filters[i],
            kernel_size=conv_kernel_size[i],
            strides=conv_strides[i],
            padding='same',
            name='decoder_conv_t_' + str(i)
        )(x)
        
        if i < n_layers - 1:
            x = BatchNormalization(name='decoder_bn_' + str(i))(x)
            x = LeakyReLU()(x)
        else:
            x = Activation('sigmoid', name='decoder_output')(x)

    decoder_output = x
    return decoder_input, decoder_output, Model(decoder_input, decoder_output, name="Decoder")

# ==========================================
# ENCODER
# ==========================================
def build_encoder(input_dim, output_dim, conv_filters, conv_kernel_size, conv_strides):
    # Number of Conv layers
    n_layers = len(conv_filters)

    # Define model input
    encoder_input = Input(shape=input_dim, name='encoder_input')
    x = encoder_input

    # Add convolutional layers 
    for i in range(n_layers):
        x = Conv2D(
            filters=conv_filters[i],
            kernel_size=conv_kernel_size[i],
            strides=conv_strides[i],
            padding='same',
            name='encoder_conv_' + str(i)
        )(x)
        x = LeakyReLU()(x)

    # Required for reshaping latent vector while building Decoder
    shape_before_flattening = K.int_shape(x)[1:]

    x = Flatten()(x)
    
    # Define model output (The Bottleneck)
    encoder_output = Dense(output_dim, name='encoder_output')(x)

    return encoder_input, encoder_output, shape_before_flattening, Model(encoder_input, encoder_output, name="Encoder")

# ==========================================
# DECODER
# ==========================================
def build_decoder(input_dim, shape_before_flattening, conv_filters, conv_kernel_size, conv_strides):
    # Number of Conv layers
    n_layers = len(conv_filters)

    # Define model input (Takes the latent vector)
    decoder_input = Input(shape=(input_dim,), name='decoder_input')

    # To get an exact mirror image of the encoder 
    x = Dense(int(np.prod(shape_before_flattening)))(decoder_input)
    x = Reshape(shape_before_flattening)(x)

    # Add transpose convolutional layers
    for i in range(n_layers):
        x = Conv2DTranspose(
            filters=conv_filters[i],
            kernel_size=conv_kernel_size[i],
            strides=conv_strides[i],
            padding='same',
            name='decoder_conv_' + str(i)
        )(x)

        # Adding a sigmoid layer at the end to restrict the outputs between 0 and 1 
        if i < n_layers - 1:
            x = LeakyReLU()(x)
        else:
            x = Activation('sigmoid')(x)

    # Define model output
    decoder_output = x

    return decoder_input, decoder_output, Model(decoder_input, decoder_output, name="Decoder")