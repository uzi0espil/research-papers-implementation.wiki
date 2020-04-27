# Overview

The authors of this [paper](https://arxiv.org/pdf/1508.04025.pdf) extended Bahdanau Attention mechanism to make it faster and better in focusing on parts of the source input sentence during translation. Since the attention mechanism used to measure the similarity between the encoder's output and the decoder's previous state, then we can compute the similarity by using the dot product of these two vectors. The dot product will produce the scores at a given decoder's step that passed to the softmax function to give the final weights. Additionally, they proposed to use the decoder's current time step instead of the previous one

The dot product is good measure of similarity between two vectors and it computes faster than training a dense layer as in Bahdanau attention.

# Luong Attention Layer

The context vector is computed similarly to Bahdanau Attention:

![f1]

where the weights are computed through softmax function:

![f2]

The difference in computing the scores:

![f3]

[f1]: https://chart.apis.google.com/chart?cht=tx&chl=\hat%20h_{(t)}%20=%20\sum_i%20\alpha_{(t,%20i)}y_{(i)}
[f2]: https://chart.apis.google.com/chart?cht=tx&chl=\alpha_{(t,%20i)}%20=%20\frac{e^{s_{(t,%20i)}}}{\sum_j%20e^{s_{(t,%20j)}}}
[f3]: https://chart.apis.google.com/chart?cht=tx&chl=s_{(t,%20i)}%20=%20h_{(t)}^Ty_{(i)}