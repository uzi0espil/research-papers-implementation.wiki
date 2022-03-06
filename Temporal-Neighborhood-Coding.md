# Contrastive Learning

An approach for improving the learned representation for a problem. Moreover, it can be used in supervised and self-supervised settings. For Supervised settings it is mainly applied for classification problems.


## Overview

Contrastive Learning can be used as a pre-step training to classification. It pushes the classes away from each other in the representation space which makes it easier then for the classifier to set the boundry decisions to split the classes.

Contrastive Learning uses a different loss than cross-entropy. Before getting into the Contrastive loss, less discuss the problem of Cross entpropy. Here are the steps where the model learns using cross-entorpy in a nutshell:

1. The image will be fed to a neural network from first layer to n-1 layer.
2. The output will be fed to the classification layer (n-layer) and through softmax activation.
3. Cross-entropy will take the one-hot encoded output and push the true label in the distribution generated from the softmax up, while the rest of the classes down. because the distribution should yield to 1.

As you can see in step 3, the cross-entropy not only tries to push the decision boundary of the classes but also forces the network to push the samples in the classification representation space to the other side of the decicion boundary. In other words, it will optimize both at the same time.

Contrastive Learning, tries to sperate the two optimizations into two different stage. The first stage will tries to learn a better representation such that, without the decision boundries, it pushes the instances from one class together and push samples from different classes away from each other. Then, the classifier would handle the second stage by freezing the network but the classification layer, to preserve the learned represntation and use cross-entropy loss to push the boundry decisions.

Contrastive Learning can be totally self-supervised by augmenting the positive class and try to push the orignal and its augmentation instances together while pushing the other samples apart. The problem is that, the other samples might be from the same class. In the supervised settings, the instance along with its augmentation instances and other instances from the same class can be pushed together. The downside, is that we are required to have a labeled dataset. The figure below illustrates the differnce between supervised and self-supervised Contrastive learning:

<img src="images/cl.PNG" width=600px>


## Contrastive Loss


### Self-supervised Conrtrastive Loss

Per batch of 2N batches, the Contrastive Loss $L_i^{self}$ takes the following form:

$$ L_i^{self} = -\log \frac{\exp(z_i \cdot z_{j(i)}/\tau)}{\sum_{k=1}^{2N} \Bbb 1_{i\neq k} \cdot \exp(z_i \cdot z_k / \tau)} $$ 

Where:

- $z_i$ is the sample (anchor), $z_j$ is the positive sample and $z_k$ is the negative sample.
- $\tau > 0$ is a scaler temperature.
- $\Bbb 1_B \in {0, 1}$ is an indicator function that returns 1 iff B evaluates as True.

In self-supervised the $z_j$ is the augmented sample of $z_i$. In the numerator, the inner product should be high because the loss is the negative log, so if you want to minimize the loss you need to maximize the inner product between the anchor and the positive example and minimize the inner product between the anchor and all negative example in the batch, as illustrated in the denominator.

### Supervised Contrastive Loss

The supervised loss for batch i in 2N batches, $L_i^{\text{sup}}$ extends the self-supervised Contrastive Loss:


$$ L_i^{self} = \frac{-1}{2N_{\tilde y_i} - 1} \sum_{j=1}^{2N} \Bbb 1_{i\neq j} \cdot \Bbb 1_{\tilde y_i = \tilde y_j} \cdot \log \frac{\exp(z_i \cdot z_{j(i)}/\tau)}{\sum_{k=1}^{2N} \Bbb 1_{i\neq k} \cdot \exp(z_i \cdot z_k / \tau)} $$ 

The above equation includes all the instances from the same class in $\sum_{j=1}^{2N} \Bbb 1_{i\neq j} \cdot \Bbb 1_{\tilde y_i = \tilde y_j}$. In other words, everywhere where i and j has the same label should maximize the numerator (be pulled together) and everything else should be pushed apart as indicated in the denominator. 


## Model and Parameters

The authers used different parameters for Resnet model, in case of resnet-200, the authors trained it for 700 epochs in stage 1 with batch size set to huge number to ensure that the it contains several positive samples. The authors used 6144 for the stage 1 and recommended batch size for the second stage.

All the results used a temperature $\tau = 0.1$, smaller temperature benefits training more than higher ones, but extremly low temperatures are harder to train due to numerical instability.


## References

- [Supervised Contrastive Learning](https://arxiv.org/pdf/2004.11362.pdf)
- [Yannic Kilcher Video](https://www.youtube.com/watch?v=MpdbFLXOOIw&ab_channel=YannicKilcher)

# Temporal Neighboring Coding

TNC is a self-supervised Contrastive Learning framework for learning a genarlizable representations for non-stationary multivariate time series. This approach takes advantage of the local smoothness of a signal's generative process to define the neihborhoods in time with stationary properties.

The authors claim that TNC is:

- efficient and easily scalable to high dimensions.
- The learned representations are transferable to many downstream tasks such as classification and clustering.
- It performs closely to the supervised techniques in the classification tasks.

The model is based on the assumption that the distributions of signals proximal in time is distinguishable from the distribution of the signal far away.

## Data and Labels

Looking at it from Contrastive Learning Prespective, the positive samples for sample at time $t$ are the samples that are proximal to it and the negative samples are samples that resides far away from $t$. In other words, the positive samples are the samples withdrawn from the neighberhood of $t$. We can define the distribution of the neighborhood as $\mathcal{N}(t, \eta \cdot \delta)$ where the distribution is centered at $t$ and length of the distribution is defined by the size of the window $\delta$ and the range of neighborhood $\eta$.

We cannot hardcode $\eta$ is the neighborhood changes from window to another, in order to dynamical define $\eta$ for each time window, we take advantage of the stationarity properties of the signal at that time. Since the neightborhood represents similar samples, the range should identify the approximate time span within which the signal remains stationary, and the generative process doesn't change. Augmented Dickey-Fuller test is used to derive $\eta$. Initially, $\eta = 1$ and gradually increasing the neighborhood size $\eta$ until the ADF rejects the hypothesis and suggests that within this neighborhood region, the signal isn't stationary anymore. This way, we find the widest neighborhood within which the siganl remains stationary. In multivariate settings, $\eta$ is the mean of $\eta$ of all signals. In addition, the author set the p-value to 0.01. The temporal neighborhood $N_t$ window is denoted as $W_t$. 

Anything outside of the $N_t$ can be labeled as negative sample in the context of Contrastive Learning, these samples are denoted $\bar N_t$. Unfortunately, this assumption can suffer from *sampling bias* problem, this bias occurs because randomly drawing negative examples from data distribtion may result in negative samples that are actually similar to the reference as the pattern/motif might be repeated in the future. In reality, even though samples within a neighborhood are all similar, we cannot make the assumption that samples outside this region are necessarly different. With that, samples from $\bar N_t$ are considered unlabeled samples and use **Postive Unlabeling** (PU) learning strategy to train the model.

In TNC, unlabeled samples are treated as negative samples **with samller weights**. Moreover, unlabeled samples should be properly weighted by assigning $\omega$ to training examples from the unlabeled cohort in the loss term in order to train an unbiased classifier. This means each sample from $N_t$ is treated as positive example with unit weight, while each sample from $\bar N_t$ is treated as a combination of a positive example with weight $\omega$ and a negative example with complementary weight $1 - \omega$.

<img src="images/tnc_equation.PNG" />

The second term of the loss equation is the PU loss

## Model

The model consists of two models that are trained jointly to minimize the Contrastive Loss objective:

- An encoder $\text{Enc(W_t)}$ that maps $W_t \in R^{D x \delta}$ to a representation $Z_t \in \Bbb R$, in a lower dimensional space.
- A Discriminator $\text{D}(Z_t, Z)$ that approximates the probability of $Z$ being the representation of a window in $N_t$. More specifically, it receives two samples from the encoding space and predicts the probability of those samples belonging to the same temporal neighborhood.

The encoder can be basically any parameteric encoder.

The complete model is illustrated in the figure below:

<img src="images/tnc.png" width=800px>


## References

- [Temporal Neighborhood Coding](https://openreview.net/pdf?id=8qDwejCuCN)
