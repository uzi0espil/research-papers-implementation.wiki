# Vision Transfomer


## Overview

Transformer has become the standard architecture in NLP but its application computer vision remain limited. This paper [1] proposes a way of using transformer architecture in computer vision tasks, called Vision Transformer (ViT), with comparable results to the state-of-the-art models. Moreover, it can exceed their performance when using a pre-trained ViT model trained on huge amount of data.

## Pros & Cons

Beside the performance gain when transfer learning is used from ViT trained on huge dataset. There are several other advantages:

**Computational efficiency** - It requires substantially fewer computational resources to train comparing to the state-of-the-art computer vision models. Also due to transformer architecture, it has become possible to train models of unprecendented size.

**Inductive Bias** - Inductive bias allows a learning algorithm to prioritize one solution or interpretation over another, independent of the observed data. Moreover, the model can express assumptions about either data-generating process or the space of solutions. The model become biased based on how its layers are composed. The type of layer imposes further relational inductive biases:

    - Dense layer has week Rel. inductive bias.
    - Conv layer has locality relational inductive bias.
    - Rnn layer has Sequentiality relational inductive bias.
    - Self-attention layer has global relational inductive bias.

ViT has much less image-specific inductive bias than CNN because in ViT, only MLP layers are local and translationally equivariant, while the self-attention layers are global. For further information about inductive bias [2].


**Hybrid Architecture** - As an alternative to raw image patches, the input sequence can be formed from feature maps of a CNN. In this hybrid model, the patch embedding projection E is applied to patches extracted from a CNN feature map.

ViT has several disadvantages as well:

**Requires huge data** - Since transformer architecture has the least inductive bias among the other algorithms, it requires a a lot of data to perform.

**Pre-trained model are required** - To get the best results, one should transfer the weights of a pre-trained ViT that is trained on big amount of data.
 

## Framework

### Preprocessing

Tha preprocessing followed Big Transfer (BiT) [3] paper, Moreover, during training:

- Image is scaled to [0, 1]
- Resized the image into a squared image with one of the following dimention [64, 128, 192, 256, 320, 384]
- Randomly Cropped the image into a smaller squared image.
- Horizontally flipped the image.

During testing only scaling and resizing the images are applied.

### Architecture

The following figure illustrates the architecture of Vision Trransformer:

<img src="./images/vit.png" />

#### Step 1

First, we break the image into patches by specifying the patch size (P), since image is squared due to preprocessing, we can interchangably using height or width of the image and square it. With that, we can compute number of patches:

$$ N_{patches} = (H / P)^2 $$

We can also compute the patch size from number of patches:

$$ P = \frac{H}{\sqrt(N_{\text{Patches}})} $$

#### Step 2

We flatten the image into PxP and project the tokens into D dimensions with a trainable **linear** projection. As in transfomer architecture, the authors use constant latent vector of Size D through all of its layers, so called d_model.

Step 1 and Step 2 can be combined together using Convolution 2D layer where:

- filers = d_model.
- kernel size = P
- stride = P
- No padding is applied.

Eventually, Conv will break the image into non-intersected n_patches where each patch is projected into d_model channels. The resulted embeddings of Step 1 and Step 2 is called **Patch Embeddings**

#### Step 3

Similar to BERT's class token, a learnable embeddings of size d_model is prepended to the patch embeddings where it should indicate the class of the image. 

In transformer, we lose the absolute and relative positions of the embeddings, therefore, the author added positional embeddings to the patch embeddings. It turned to be very crucial step, as training without it has degraded the performance. The authors used many variations of the positional embeddings, but ended up using 1D learnable position embeddings since no significant improvements came from the variants.

#### Step 4

The typical transformer's encoder that is shown on the right side. More information can be found here [4]. What is different is that the authors used GELU non-linear activation in the MLP layers. In addition, it is important to remember is that the output of the encoder is constant and equal to d_model. The encoder is repeated N times.

#### Step 5

At the end of N encoder, the authors only took the class embeddings, flattened them. The rest aren't used for classifying the image. The author tried to only use image-patch embeddings, globally average-pooling them, followed by a linear classifier, similar to ResNet's final feature map. But it performed very poorly due mainly by the requirement for a different learning-rate.

#### Step 6

The classification head is implemented by a MLP with one hidden layer at pre-training time and by a single linear layer at fine-tunning time. The loss is categorical cross-entropy from logits.

### Training

The authors used Adam optimizer with $\beta_1 = 0.9$ and $\beta_2 = 0.999$, batch size of 4096 and apply a high weight decay of 0.1 which found useful for transfer of all models.

In fine-tuning step, they used SGD with momentum and batch size of 512.

## Attention Maps

The attention scores at the end of the model will have the following shape:

$$ [N_\text{encoders}, N_\text{heads}, P + 1, P + 1] $$

We added 1 to the tokens because we added the class token in step 3. 
In section D.8, the authors explained the steps to generate the attention maps:

1. Average the attention weights across all heads.
2. Recursively multiply the weight matrices of all layers.
3. Build the attention map from the class token embeddings, normalize it and resize it to the original image.
4. Multiply the attention map with the original image.

In [5], the authors emphasized the importance of taking residual connection into account when building the attention map. In a transformer block, both self-attention and dense networks are wrapped by residual connections. These connections play a significant role in typing correponding positions in different layers. Hence, to compute the attention map, we account for residual connections by:

- Adding an identity matrix to the attention matrix.
- Re-normalize the weights by summing across P + 1 axes.

before we recursively multiple the weights as in (2).

## References and further readings

- [1] [Vision Transformer](https://arxiv.org/pdf/2010.11929.pdf)
- [2] [Inductive Bias](https://stackoverflow.com/questions/35655267/what-is-inductive-bias-in-machine-learning)
- [3] [Big Transfer](https://arxiv.org/pdf/1912.11370.pdf)
- [4] [Transformer Wiki](https://github.com/uzi0espil/research-papers-implementation/wiki/Attention-Is-All-You-Need)
- [5] [Quantifying Attention Flow in Transformers](https://arxiv.org/pdf/2005.00928.pdf)
