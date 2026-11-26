import torch
import random

# adapted from https://github.com/HMCL-UNIST/Continual-Traversability-Learning

class ImostDataBuffer:
    def __init__(self, lambda_param_for_js_filtering=2, device='cuda'):
        """
        Initialize the buffer with the specified parameters.
        
        Args:
        KNN_hyperparameter: The number of neighbors for KNN.
        lambda_param_for_js_filtering: Threshold for Jensen-Shannon filtering.
        device: Device to run the computations ('cpu' or 'cuda').
        """
        self.device = device  # Set the device (CPU or GPU)
        self.input_clusters = []  # stores clusters of input-output pairs
        self.lambda_param_for_js_filtering = lambda_param_for_js_filtering # lambda_param_for_js_filtering
        self.limit = 20 # maximum number of images per cluster to save
        self.mean = []
        self.std = []

    def batch_to_cluster(self, filenames, feature_batch, mean, std):
        """
        Create a cluster based on the new input-output batch.
        A cluster contains the new inputs, outputs, and the mean of the new input batch.
        """
        clusters = []
        for i in range(len(feature_batch)):
            cluster = {
                "filenames": [filenames[i]],
                "features": [feature_batch[i].detach().cpu()],
            }
            clusters.append(cluster)
            self.mean.append(mean[i].squeeze())
            self.std.append(std[i].squeeze())
        return clusters

    def compute_jensen_shannon(self, feature_batch):
        """
        Optimized computation of Jensen-Shannon divergence for each stored cluster.
        """

        means = torch.zeros((len(feature_batch), feature_batch[0].shape[-1])).to(feature_batch[0].device)
        stds = torch.zeros((len(feature_batch), feature_batch[0].shape[-1])).to(feature_batch[0].device)

        for i in range(len(feature_batch)):
            means[i] = feature_batch[i].mean(dim=0)
            stds[i] = feature_batch[i].std(dim=0)

        distances = torch.zeros((len(self.input_clusters), len(feature_batch)))

        stored_mean = torch.stack(self.mean)
        stored_std = torch.stack(self.std)

        distances = jensen_shannon_divergence_pairwise(means, stds, stored_mean, stored_std)

        return distances, means, stds

    def update_clusters(self, filenames, new_input_batch, clusterid):
        # cluster_id = self.get_clusters(means)

        if len(clusterid) != len(new_input_batch):
            return
        
        for id, (cluster_id, new_data) in enumerate(zip(clusterid, new_input_batch)):

            self.input_clusters[cluster_id]["features"].append(new_data.detach().cpu())
            self.input_clusters[cluster_id]["filenames"].append(filenames[id])
            features = torch.cat(self.input_clusters[id]["features"])
            mean = features.mean(dim=0).to(new_data.device)
            std = features.std(dim=0).to(new_data.device)
            self.mean[cluster_id] = mean
            self.std[cluster_id] = std

            current_len = len(self.input_clusters[cluster_id]["features"])
            if current_len > self.limit:
                indices_to_keep = random.sample(range(current_len), self.limit)
                for key in ["features", "filenames"]:
                    self.input_clusters[cluster_id][key] = [self.input_clusters[cluster_id][key][j] for j in indices_to_keep]
                print("deleted data!")


    def create_cluster(self, filenames, feature_batch, mean=None, std=None):
        """
        Initialize data clustering by processing the new input-output batch and storing the resulting clusters.
        """
        if mean is None or std is None:
            mean = feature_batch.mean(dim=1).to(feature_batch.device)
            std = feature_batch.std(dim=1).to(feature_batch.device)
        new_cluster = self.batch_to_cluster(filenames, feature_batch, mean, std)
        self.input_clusters.extend(new_cluster)

    def compute_imost_update(self, filenames, feature_batch):
        """
        Append a new batch to the buffer if it is sufficiently distinct (based on JS divergence).
        """
        if len(self.input_clusters) == 0:
            self.create_cluster([filenames[0]], feature_batch[0].unsqueeze(0))
            feature_batch = feature_batch[1:]
            filenames = filenames[1:]

        # compute distances 
        distances_to_collected_clusters, means, stds = self.compute_jensen_shannon(feature_batch)
        
        # add new cluster if too far 
        min_distances, cluster_id = distances_to_collected_clusters.min(dim=1)
        print(min_distances)
        mask = min_distances > self.lambda_param_for_js_filtering

        if mask.any():
            indices = mask.nonzero(as_tuple=False)
            self.create_cluster([filenames[i] for i in indices], [feature_batch[i] for i in indices], [means[i] for i in indices], [stds[i] for i in indices])

        # update cluster values
        if (~mask).any():
            indices2 = ~mask.nonzero(as_tuple=False)
            self.update_clusters([filenames[i] for i in indices2], [feature_batch[i] for i in indices2], [cluster_id[i] for i in indices2])

        return self.recall_cluster_data()

    def recall_cluster_data(self):
        """
        Return an input-output pair from the stored clusters.
        """        
        filenames = []
        for cluster in self.input_clusters:
            random_index = torch.randint(0, len(cluster["filenames"]), (1,)).item()
            filenames.append(cluster["filenames"][random_index])
        print(f"IMOST selected {len(filenames)} images.")
        return filenames
    


def kl_divergence_multivariate(mu_p, sigma_p, mu_q, sigma_q):
    """
    Compute KL divergence KL(p||q) for multivariate Gaussian with diagonal covariance.
    
    Args:
        mu_p, mu_q: mean vectors of shape [..., D]
        sigma_p, sigma_q: std vectors of shape [..., D]
    
    Returns:
        KL divergence (scalar per distribution pair)
    """
    # KL divergence for diagonal Gaussian: sum over dimensions
    kl = torch.mean(
        torch.log(sigma_q / sigma_p) + 
        (sigma_p**2 + (mu_p - mu_q)**2) / (2 * sigma_q**2) - 0.5,
        dim=-1
    )
    return kl

def jensen_shannon_divergence_pairwise(mu1, sigma1, mu2, sigma2):
    """
    Compute pairwise Jensen-Shannon divergence between two sets of Gaussians.
    
    Args:
        V1: tensor of shape [X, 2, 768] where V1[:, 0, :] are means, V1[:, 1, :] are stds
        V2: tensor of shape [Y, 2, 768] where V2[:, 0, :] are means, V2[:, 1, :] are stds
    
    Returns:
        djs: tensor of shape [X, Y] with pairwise JS divergences
    """
    
    # Expand for pairwise computation
    mu1 = mu1.unsqueeze(1)  # [X, 1, 768]
    sigma1 = sigma1.unsqueeze(1)  # [X, 1, 768]
    mu2 = mu2.unsqueeze(0)  # [1, Y, 768]
    sigma2 = sigma2.unsqueeze(0)  # [1, Y, 768]
    
    # Compute KL(V1||V2) and KL(V2||V1)
    kl_1_2 = kl_divergence_multivariate(mu1, sigma1, mu2, sigma2)  # [X, Y]
    kl_2_1 = kl_divergence_multivariate(mu2, sigma2, mu1, sigma1)  # [X, Y]
    
    # Jensen-Shannon divergence
    djs = 0.5 * kl_1_2 + 0.5 * kl_2_1  # [X, Y]
    
    return djs

    


