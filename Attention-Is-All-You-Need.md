# Overview

The authors of this paper propose a model that entirely depends on attention mechanism without relying on any recurrent neural network for Neural Machine Translation problems. This model can be trained significantly faster than architectures based on RNN or CNN. Additionally, the model outperforms these architectures in NMT.

# Model Architecture

Transformer is an Encoder-Decoder model-based architecture that uses attention mechanism only without relying on any RNN or CNN. The following figure shows the complete architecture of the transformer:

<img src="images/transformer.png" width="600px" />

The left side is the Encoder whereas the right side illustrates the Decoder's architecture.

#### Encoder

The Encoder takes as an input a batch of sequences of (batch size, max sequence length) where it passes through:

- Embedding layer.
- Positional Embedding.
- Stack that is repeated N times. Each stack consists of:
    - Skipped connections followed by Normalization Layer
    - Multi-Head Attention
    - Point-wise feed forward Neural Network

Finally, the output of the final stack in the Encoder is passed to the Decoder.

#### Decoder

The Decoder on the right hand side takes the target sequence as input shifted one time step to the right. Additionally, it takes the output of the Encoder, the data flow is similar to the Encoder with some changes in the stack block, the flow is as following:

- Embedding layer.
- Positional Embedding.
- A stack that is repeated N times (Same N as in the encoder), and for each stack, we pass the output of the encoder to it, it consists of:
    - Skipped connections.
    - Masked Multi-Head Attention and Multi-Head Attention
    - Point-wise feed forward Neural Network
- The output layer is a dense layer using the softmax activation function.

Losing the RNN or CNN models has made the model sequenceless. Moreover, instead of feeding the whole sequence as a single sample and then we do backpropagations (for batch size 1), each step of the sequence can be used for backpropagation (when batch size is 1) in the transformer architecture. To deal with sequences, the model uses a modified version of self-attention layer called **Multi-Head Attention (MHA)** layer. 

However, one problem when using MHA is that it doesn't encode the location of the word in the sentence as in RNN. Being that, we need somehow to provide this information to MHA. So the authors developed a **Positional Encoding** to encode where the position of the words are when they are pushed through the network. The normalization layer is mainly used to effectively keep the positional encoding stable as it might get disturbed during backpropagation.

#### Positional Encoding

It is a way to encode the position of the instance in the sequence. In transformer model, the absolute and relatvie position of the instance are lost since the model treat each instance independently (In 
time distributed manner) and the model lost the sense of sequences when we dropped RNN layers.

Being that, we need somehow to encode the position of the instance and feed it to the network. Positional Encoding is a d-dimensional space that can be learned by the model similarly to word embeddings, however, the authors of transformer model preferred fixed positional encoding as both yields similar results and the model has less trainable parameters to learn and therefore can focus on the main task.

The authors used vector of sines and consines to encode each position, where each sin-consine pair rotates at a different frequency. The idea is to make near by positions very similar (affinity).

The equation used to build the embeddings are:

![F1]

![F2]

where *d<sub>max</sub>* should be an even number, *i* is half the size of maximum depth where the even vector is passed to sin function and the odd vector is passed to the cos function. Finally, the shape of *PE* should be broadcasable for addition. For further information see the Positional Encoder notebook.

With that, The embedding layer will learn the relative position of the words (how the words are close in meaning) where as the positional layer will learn the absolute position of the word. Adding them together should shift the words and make it easier for the model to find similarity and determine where to focus its attention while predicting the target.


#### Multi-Head Attention

To understand MHA, we need first understand scaled self-attention mechanism. The self-attention can be broken into six steps:

<img src="images/scaled_attention.png" width=400px>

1. We create three vectors from each of the encoder's input vector (the embedding of each word). Moreover, for each word, we create a Query, Value and Key vectors. These vectors are created by multiplying them with matrices that are trained during training process (Dense layer). Regardless of the batch dimension, each Matrix should have the leading dimension equal to the embedding dimension.

2. Calculate the score by taking the dot product of *query vector* with the *key vector* of the respective word we are scoring. So if we are processing the self-attention for the word at position #1, then the first score would be the dot product of q<sub>1</sub> and k<sub>1</sub>, the second score would be the dot product of q<sub>1</sub> and k<sub>2</sub>.

3. We add the masking vectors to the score to zero out the future cells or the padded values.

4. We pass the scores to a softmax function.

5. We multiply each vector by the softmax score to highlight the words we want focus on and reduce the effect of irrelevant words.

6. Sum up the weighted value vectors. This produces the output of the self-attention layer for the given position.

For simplicity, the previous steps are computing vectors for a word but they can be formulated with matrices for faster computation. However, as a property of matrix multiplication of which the result will have a standard deviation very close to the square root of the number of inputs, then we need to scale the multiplication of Q and K with square root of the dimension (embedding dimension in this case), you can learn more about it, in my answer [here](https://stackoverflow.com/questions/58355854/initialisation-of-weights-for-deeplearning-model/58361825#58361825):

![F3]

Now, the MHA expands self-attention layer further with the following steps:

<img src="images/multi_head_attention.png" width=400px />

1. Linear transformation of the matrices.
2. split into heads.
3. Scaled dot-product attention.
4. Concatenation of heads.
5. Linear transformation.

The intuition behind linear transformation and split is that a word in a sentence for instance does not encode one thing, it can encode many things, like, verb, past simple, or simply to it refer to in a sentence. Therefore, we project the words into different sub-spaces and have a different Q, K and V for each subspace hoping that each split head/subspace will encode something about the word's characteristics.

After we compute the multi-head, we concatenate the results of all the multi-head, now to solve the problem of different dimensionality, we pass the concatenated results to Dense layer to encode the representation to same shape as the input. With that, we can pass the results to point-wise feed forward neural network.

### Point-wise Feed forward Network

It is just a timely distributed feed forward network of two fully connected layers, The first one is followed by ReLU activation while the other is just applying Linear Activation.

# References and Further Readings

The above notes are a compilation from following resources:

- [Attention is all you need](https://arxiv.org/abs/1706.03762)
- [Tensorflow Transformer tutorial](https://www.tensorflow.org/tutorials/text/transformer)
- [The illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [Positional Encoding Walk-through](https://github.com/tensorflow/examples/blob/master/community/en/position_encoding.ipynb)
- [Hands-on ML with Scikit-learn, keras and Tensorflow](https://github.com/ageron/handson-ml2)

[F1]: https://chart.apis.google.com/chart?cht=tx&chl=\text{PE}{(\text{pos},%202i)}%20=%20\sin(\text{pos}/10000^{2i/d{max}})
[F2]: https://chart.apis.google.com/chart?cht=tx&chl=\text{PE}_{(\text{pos},%202i+1)}%20=%20\cos(\text{pos}/10000^{2i/d_{max}})
[F3]: https://chart.apis.google.com/chart?cht=tx&chl=\text{softmax}_k%20\bigl(\frac{QK^T}{\sqrt{d_k}}\bigr)V