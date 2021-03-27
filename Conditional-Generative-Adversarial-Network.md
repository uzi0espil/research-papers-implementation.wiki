# Overview

This paper extends the original Generative Adversarial Network (GAN) and condition the generation based on class labels. For example, generate a new face based on gender.

GANs consists of two components; generator $G$ and discriminator $D$. These two components are individual neural networks that compete with each other in the hope that this competition will push each other to excel. Moreover, both constantly try to outsmart each other in a zero-sum game. As training advances, the game may end up in a state that no player would be better off changing their own strategy. This state is called *Nash equilibrium*.

Formally, the Generator tries to a learn the true distribution $P_g$ over training data $X$, by using a simpler distribution that is easy to evaluate such as Gaussian Distribution $P_z(z)$ and the Discriminator $D(X; \theta_d)$ outputs a single scalar representing the probability that x came from training data rather than $P_g$.

As mentioned before, both are trained together in zero-sum game with value function $V(G, D)$, the final objective function is expressed as following:

![F1]

Based on the last formula, we have no control on the data generation process. To tackle this, we can condition the generation by conditioning both the Generator and Discriminator by one or more variables $C$. In MLP case, we concatenate sampling with the prior distribution $p_z(z)$ and the condition variables before feeding it to the hidden layers. Same goes for the Discriminator. With that, the objective function would be:

![F2]

# Model

The label variables are usually encoded prior to feeding it to the network. The authors used one-hot encoding technique. Then, they merged the encoded classes with the samples from the prior distribution in the case of the Generator. Regarding the Discriminator, the encoded classes are concatenated with the real or faked data. Another techinque not introduced in the paper is by projecting the labels onto embeddings, then concatenate the embeddings with the samples from the prior distribution.

Condition GAN in MLP is simple and straight-forward. However, it is more complicated to condition GAN with different architecture such as in Deep Convolutional Generative Adversarial Networks (DCGANs). The Generator in DCGAN is conditioned in the same manners as in the MLP before feeding it to a convolutional neural network as seen in the figure below

<img src="images/generator-onehot.png" width=600px/>

On the other hand, the Discriminator will take the image and pass it through convolutions and then condition the feature map by concatenate the encoded conditional variables with the flattened version of the final feature map as shown the figure below:

<img src="images/discriminator-onehot.png" width=600px/>

In case of using embeddings instead of one-hot encoding, we can concatenate the conditional variable as a new channel to the image, first we project the label to its embeddings, then project it onto the correct dimension which is equal to $\text{img}_w * \text{img}_h$. Finally, we reshape it and concatenate it as a channel, the figure illustrates it:

<img src="images/generator-embeddings.png" width=600px/>

Similarly, we concatante the embeddings as a channel in the Discriminator before feeding it to the convolutional layers:

<img src="images/discriminator-embeddings.png" width=600px/>

Regardless of the input's concatenation, we don't need to modify the model or the objective function further. Everything is already expressed in the GAN model.


# Reference and Further Readings

- [Conditional Generative Adversarial Networks](https://arxiv.org/pdf/1411.1784.pdf).
- [How to Develop a cGAN from scratch](https://machinelearningmastery.com/how-to-develop-a-conditional-generative-adversarial-network-from-scratch/).
- [Understanding the notation of GANs objective function](https://ai.stackexchange.com/questions/11793/understanding-notation-of-goodfellows-gan-objective-function)

[F1]: https://chart.apis.google.com/chart?cht=tx&chl=\min_G\max_D{V(D,%20G)}%20=%20\min_G\max_D%20\left[\;%20\mathbb{E}_{X%20\sim%20p_{data}}[log%20\;%20D(X)]%20+%20\;%20\mathbb{E}_{z%20\sim%20p_{z}}[log%20\;%20(1%20-%20D(G(z)))]%20\right]
[F2]: https://chart.apis.google.com/chart?cht=tx&chl=\min_G\max_D{V(D,%20G)}%20=%20\min_G\max_D%20\left[\;%20\mathbb{E}_{X%20\sim%20p_{data}}[log%20\;%20D(X|C)]%20+%20\;%20\mathbb{E}_{z%20\sim%20p_{z}}[log%20\;%20(1%20-%20D(G(z|C)))]%20\right]