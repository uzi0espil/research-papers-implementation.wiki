# Variational Embeddings of Animal Motion

In this paper, the authors propose a probabilistic machine learning framework for discovery of the latent structure of animal behavior given an input time series obtained from markless pose estimation tools. Moreover, this framework provides a robust tool for unsupervised quantification of behavior identification.


## Framework pipeline

The paper presents multiple steps to qunatify the behvaior:

- Project the time series into a smaller rich representation using Variation Recurrent Autoencoder.
- Cluster the encoded features using a clustering algorithm.
- Group the clusters into communities using Markov Transition Graph.

## Model

The model follows the work on Variational Recurrent Autoencoder in [1]. The encoder/decoder architectures mainly consist of Bidirectional recurrent layers of GRUs where the latent random variables are incorporated in the hidden state to model the variability observed in the sequential data and to model the dependencies between the latent random variables across timeteps. one of the differences in the model presented in VAME is that the VRAE consists of two decoders, instead of the typical decoder:

- Decoder for reconstructing the inputs
- Decoder for reconstructing the future window.

The latter will enforce the model to learn the spatiotemporal dependencies between the current window $t_{wi}$ and next window $t_{wi+1}$. Another difference, is that the Kullback-divergence is 

In addition, the authors introduced a loss term to forces the encoder to learn a more defined cluster boundary, called `cluster loss`, $\mathcal{L}_\text{cluster}$. The cluster loss is computed with the following steps:

- Compute the Gram Matrix of the encoded hidden states.
- Compute the largest $k$ eigenvectors of the Gram Matrix.
- Take the sum of squares of the $k$ first singular values.

This term can act as a regularization term for learning $Z_i$.

In addition, the authors do an adaptive annealing schuduler to let the model learn first the reconstruction of the data and the future steps before the Kullback divergence loss and cluster loss terms are introduced. In other words, the model starts learning from the reconstructions losses first, and then gradually weigh-in Kullback-divergence and cluster losses. Then if there is no improvement on the losses for a certain amount of epochs, the model stops learning.

The final loss function is computed as following:

$$
\mathcal{L}_\text{total} = \mathcal{L}_\text{reconstruction} + \mathcal{L}_\text{prediction} + \mathcal{L}_\text{KL} + \mathcal{L}_\text{cluster} 
$$

## Clustering

The authors use KMeans clustering algorithm to cluster the encoded motifs into classes of behaviors.

## Community Detection

After clustering, we can use model the transition from one behavior to another (cluster class to another) as a discrete-time Markov chain where the transition probability into a future motif is only dependent on the present motif. The transition matrix can be used to build a transition graphs where each node in the graph represents a cluster and the edges between the nodes represent the probability transition from one to another.

In order to hierarchically represent the behavioral motifs, we can iteratively group two nodes based on a cost function, then update the transition matrix until the transition matrix is empty. Eventually we will end up with a binary Tree where the leaves contain the clusters. The following Psudocode illustrates the steps for converting a Markov Transition Graph to Binary Tree:

~~~pseudocode
transition_matrix <- KxK containing the probabilty transitions.
motif_precentage <- K elements percentage of occurances of motifs in the testing set.
levels <- K elements, indicate the level of the cluster in the tree, initially zeros.
merge_nodes <- K elements of tuple, storing each nodes that are grouped together.

While sum(transition_matrix) > 0 Do
    nodes <- min(merge_cost(transition_matrix, motif_precentage))
    
    for node in nodes Do
        levels[node] <- levels[node] + 1
        
    left, right <- nodes
    transition_matrix[right] <- transition_matrix[right] + transition_matrix[left]
    transition_matrix[left] <- 0
    
return merge_nodes
~~~

The `merge_nodes` will contain list of pairs where the early pairs are highly close to each other, the pairs drift apart the closer to the end of the list. So when we build the tree, we build it recursively starting from the end of the `merge_nodes` list.

The cost function used in the paper is as following:

$$
C_R = \text{min}_{i, j}(\sum_{i, j} \frac{U_i + U_j}{T_{ij} + T_{ji}})
$$

Where $U_i$ is the precentage of availability of the cluster i in the set and $T_{ij}$ is the probability that cluster i transit to cluster j. As you can see, the higher the transition compared to their usage the more closer we group the two nodes together.

Finally, the communities are obtained by cutting the binary tree at certain level, similar to hierarchical clustering approached used from dendrograms.

## References

- [1] [IDENTIFYING BEHAVIORAL STRUCTURE FROM DEEP VARIATIONAL EMBEDDINGS OF ANIMAL MOTION](https://www.biorxiv.org/content/10.1101/2020.05.14.095430v1.full.pdf)
- [2] [A Recurrent Latent Variable Model for Sequential Data](https://arxiv.org/pdf/1506.02216.pdf)
