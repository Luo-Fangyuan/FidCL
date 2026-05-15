import torch
import torch.nn as nn
import numpy as np
import faiss

# import os

# os.environ['CUDA_VISIBLE_DEVICES'] = '1'

class Neighbor(nn.Module):
    def __init__(self, num_centroids, num_kmeans, clus_num_iters):
        super(Neighbor, self).__init__()
        # self.device = args.device
        self.num_centroids = num_centroids
        self.num_kmeans = num_kmeans
        self.clus_num_iters = clus_num_iters

    def repeat_1d_tensor(self, t, num_reps):
        return t.unsqueeze(1).expand(-1, num_reps)

    def __get_close_nei_in_back(self, indices, each_k_idx, cluster_labels, back_nei_idxs, k):
        # get which neighbors are close in the background set
        batch_labels = cluster_labels[each_k_idx][indices]
        top_cluster_labels = cluster_labels[each_k_idx][back_nei_idxs]
        batch_labels = self.repeat_1d_tensor(batch_labels, k) # 将batch label复制了k份

        curr_close_nei = torch.eq(batch_labels, top_cluster_labels) # 将batch label和top cluster label进行逐元素比较，相同为true，否则为false，实则取交集
        return curr_close_nei

    def forward(self, embed_matrix, top_k):
        n_data, d = embed_matrix.shape
        similarity = torch.matmul(embed_matrix, torch.transpose(embed_matrix, 1, 0).detach()).cuda()
        similarity += (torch.eye(n_data) * 10).cuda() #计算两两embedding之间的相似性，并将自己与自己的相似性调整到最大

        _, I_knn = similarity.topk(k=top_k, dim=1, largest=True, sorted=True) # 为每个embedding找到与自己最相似的前top-k个
        tmp = torch.LongTensor(np.arange(n_data)).unsqueeze(-1)

        # knn_neighbor = self.create_sparse(I_knn)
        # locality = knn_neighbor * adj

        ncentroids = self.num_centroids #聚类中心个数
        niter = self.clus_num_iters #聚类轮次

        pred_labels = []

        for seed in range(self.num_kmeans):
            kmeans = faiss.Kmeans(d, ncentroids, niter=niter, gpu=False, seed=seed + 1234)
            kmeans.train(embed_matrix.cpu().detach())
            _, I_kmeans = kmeans.index.search(embed_matrix.cpu().detach(), 1)

            clust_labels = I_kmeans[: ,0] #找到每个embedding的聚类标签

            pred_labels.append(clust_labels)

        pred_labels = np.stack(pred_labels, axis=0)
        cluster_labels = torch.from_numpy(pred_labels).long()

        all_close_nei_in_back = None
        with torch.no_grad():
            for each_k_idx in range(self.num_kmeans):
                curr_close_nei = self.__get_close_nei_in_back(tmp.squeeze(-1), each_k_idx, cluster_labels, I_knn.cpu(), I_knn.shape[1])

                if all_close_nei_in_back is None:
                    all_close_nei_in_back = curr_close_nei
                else:
                    all_close_nei_in_back = all_close_nei_in_back | curr_close_nei

        all_close_nei_in_back = all_close_nei_in_back.cuda()

        globality = self.create_sparse_revised(I_knn, all_close_nei_in_back)

        # pos_ = locality + globality

        return globality.coalesce()._indices(), I_knn.shape[1]

    def create_sparse(self, I):

        similar = I.reshape(-1).tolist()
        index = np.repeat(range(I.shape[0]), I.shape[1])

        assert len(similar) == len(index)
        indices = torch.tensor([index, similar]).to(self.device)
        result = torch.sparse_coo_tensor(indices, torch.ones_like(I.reshape(-1)), [I.shape[0], I.shape[0]])

        return result

    def create_sparse_revised(self, I, all_close_nei_in_back):
        n_data, k = I.shape[0], I.shape[1]

        index = []
        similar = []
        for j in range(I.shape[0]):
            for i in range(k):
                index.append(int(j))
                similar.append(I[j][i].item())

        index = torch.masked_select(torch.LongTensor(index).cuda(), all_close_nei_in_back.reshape(-1))
        similar = torch.masked_select(torch.LongTensor(similar).cuda(), all_close_nei_in_back.reshape(-1))

        assert len(similar) == len(index)
        indices = torch.tensor([index.cpu().numpy().tolist(), similar.cpu().numpy().tolist()]).cuda()
        result = torch.sparse_coo_tensor(indices, torch.ones(len(index)).cuda(), [n_data, n_data])

        return result


# if __name__ == '__main__':
#     import argparse
#     import torch.nn.functional as F
#
#
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--num_centroids', type=int, default=20)
#     parser.add_argument('--num_kmeans', type=int, default=10)
#     parser.add_argument('--clus_num_iters', type=int, default=10)
#     args = parser.parse_args()
#     Neighbor = Neighbor(args)
#     data = torch.randn(50, 8)
#     ind, k = Neighbor(F.normalize(data, dim=-1, p=2), 5)
#     print(ind)
#     print(k)