# Overview

This paper is inspired by Machine Translation and Object Detection. The authors introduced two attention based image caption generators model that is trained using a standard, deterministic backpropagation.

The attention technique allows the model to focus on part on the image while predicting the current word. For example, when you describe a room, you look at the objects in the room as you are describing it. Because of this technique, it allows us to gain insight and interpret the results of *where* and *what* the attention was focusing on while predicting the current word.

# Model

The model architecture is similar to the attention-based Encoder-Decoder NMT model. However, we use CNN in encoder to encode the images rather than an RNN and then we feed it to the decoder.

## Encoder

As mentioned before, encoder uses CNN in order to extract a set of feature vectors from the images unlike previous work that uses fully connected layers. We can use a pre-trained image model like VGG or Inception to compress the images and extract the set of feature vectors from the latent representation.

## Decoder

The decoder is based on LSTM RNN that attends over the image to predict the next word using either:

- Deterministic *Soft* Attention as in Bahdanau et al.
- Stocastic *Hard* Attention.