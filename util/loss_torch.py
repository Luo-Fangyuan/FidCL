import torch
import torch.nn.functional as F
import torch.nn as nn
import copy
import numpy as np

def bpr_loss(user_emb, pos_item_emb, neg_item_emb):
    pos_score = torch.mul(user_emb, pos_item_emb).sum(dim=1)
    neg_score = torch.mul(user_emb, neg_item_emb).sum(dim=1)
    loss = -torch.log(10e-6 + torch.sigmoid(pos_score - neg_score))
    return torch.mean(loss)

def triplet_loss(user_emb, pos_item_emb, neg_item_emb):
    pos_score = ((user_emb-pos_item_emb)**2).sum(dim=1)
    neg_score = ((user_emb-neg_item_emb)**2).sum(dim=1)
    loss = F.relu(pos_score-neg_score+0.5)
    return torch.mean(loss)



def l2_reg_loss(reg, *args):
    emb_loss = 0
    for emb in args:
        emb_loss += torch.norm(emb, p=2)/emb.shape[0]
    return emb_loss * reg

def get_neighbor_aggregate_loss(ssl_lambda, embedding1, embedding2, tau):
    embedding1 = torch.nn.functional.normalize(embedding1)
    embedding2 = torch.nn.functional.normalize(embedding2)

    pos_score = (embedding1 * embedding2).sum(dim=-1)
    pos_score = torch.exp(pos_score / tau)

    total_score = torch.matmul(embedding1, embedding2.transpose(0, 1)) + torch.matmul(embedding1, embedding1.transpose(0, 1))
    total_score = torch.exp(total_score / tau).sum(dim=1)

    na_loss = pos_score / total_score + 10e-6

    na_loss = -torch.log(na_loss)
    na_loss = torch.mean(na_loss)
    return na_loss * ssl_lambda

def batch_softmax_loss(user_emb, item_emb, temperature):
    user_emb, item_emb = F.normalize(user_emb, dim=1), F.normalize(item_emb, dim=1)
    pos_score = (user_emb * item_emb).sum(dim=-1)
    pos_score = torch.exp(pos_score / temperature)
    ttl_score = torch.matmul(user_emb, item_emb.transpose(0, 1))
    ttl_score = torch.exp(ttl_score / temperature).sum(dim=1)
    loss = -torch.log(pos_score / ttl_score+10e-6)
    return torch.mean(loss)


def InfoNCE(view1, view2, temperature: float, b_cos: bool = True):
    """
    Args:
        view1: (torch.Tensor - N x D)
        view2: (torch.Tensor - N x D)
        temperature: float
        b_cos (bool)

    Return: Average InfoNCE Loss
    """
    if b_cos:
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)

    pos_score = (view1 @ view2.T) / temperature
    score = torch.diag(F.log_softmax(pos_score, dim=1))
    return -score.mean()

def loss_fn(x, y):
    x = F.normalize(x, dim=-1, p=2)
    y = F.normalize(y, dim=-1, p=2)

    return (2 - 2 * (x * y).sum(dim=-1)).sum() / x.shape[0]

def id_loss_fn(x, pos_pairs, dec_rate):
    # assert x.shape == y.shape
    loss = None
    x = (x - x.mean(0)) / x.std(0)
    # y = (y - y.mean(0)) / y.std(0)
    for edge_index in pos_pairs:
        # view1, view2 = x[edge_index[0]], x[edge_index[1]]
        emb_1, emb_2 = x[edge_index[0]], x[edge_index[1]]
        N = emb_1.shape[0]
        # c = torch.mm(emb_1.T, emb_2)
        c1 = torch.mm(emb_1.T, emb_1)
        c2 = torch.mm(emb_2.T, emb_2)

        # c = c / N
        c1 = c1 / N
        c2 = c2 / N

        loss_inv = (emb_1 - emb_2).pow(2).mean()
        iden = torch.tensor(np.eye(c1.shape[0])).cuda()
        loss_dec1 = (iden - c1).pow(2).sum()
        loss_dec2 = (iden - c2).pow(2).sum()
        l = loss_inv + dec_rate * (loss_dec1 + loss_dec2)
        loss = l if loss is None else loss+l
    return loss / len(pos_pairs)

def _similarity(h1: torch.Tensor, h2: torch.Tensor):
    h1 = F.normalize(h1)
    h2 = F.normalize(h2)
    return h1 @ h2.t()

# class COSTA_InfoNCE(object):
#     def __init__(self, tau):
#         super(InfoNCE, self).__init__()
#         self.tau = tau
#
#     def compute(self, anchor, sample):
#         sim = _similarity(anchor, sample) / self.tau
#         exp_sim = torch.exp(sim)
#         log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True))
#         loss = log_prob.diag()
#         return -loss.mean()
#
#     def __call__(self, anchor, sample) -> torch.FloatTensor:
#         loss = self.compute(anchor, sample)
#         return loss

def COSTA_InfoNCE(anchor, sample, tau):
    sim = _similarity(anchor, sample) / tau
    exp_sim = torch.exp(sim)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True))
    loss = log_prob.diag()
    return loss

def DebiasInfoNCE(view1, view2, temperature: float, beta: float, b_cos: bool = True):
    """
    Args:
        view1: (torch.Tensor - N x D)
        view2: (torch.Tensor - N x D)
        temperature: float
        b_cos (bool)

    Return: Average InfoNCE Loss
    """
    if b_cos:
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)

    pos_score = (view1 @ view2.T) / temperature
    # bias_weight = pow(1 - F.sigmoid(view1 @ view2.T), beta)
    bias_weight = pow(1 - 0.5 * (F.cosine_similarity(view1.unsqueeze(1), view2.unsqueeze(0), dim=-1) + 1), beta).detach()
    bias_weight = bias_weight.fill_diagonal_(1)
    score = torch.diag(F.log_softmax(torch.mul(bias_weight, pos_score), dim=1))
    return -score.mean()

def DebiasInfoNCElightccf(view1, view2, temperature: float, beta: float):
    """
    Args:
        view1: (torch.Tensor - N x D)
        view2: (torch.Tensor - N x D)
        temperature: float
        b_cos (bool)

    Return: Average InfoNCE Loss
    """
    view1 = torch.nn.functional.normalize(view1)
    view2 = torch.nn.functional.normalize(view2)

    pos_score = (view1 * view2).sum(dim=-1) #batch个分数
    pos_score = torch.exp(pos_score / temperature)

    bias_weight1 = pow(1 - torch.nn.functional.normalize(torch.matmul(view1, view2.transpose(0, 1))), beta).detach()
    bias_weight2 = pow(1 - torch.nn.functional.normalize(torch.matmul(view1, view1.transpose(0, 1))), beta).detach()
    #
    # bias_weight1 = pow(1.01 - 0.5 * (torch.matmul(view1, view2.transpose(0, 1) + 1)), beta).detach()
    # bias_weight2 = pow(1.01 - 0.5 * (torch.matmul(view1, view1.transpose(0, 1) + 1)), beta).detach()

    total_score = bias_weight1 * torch.matmul(view1, view2.transpose(0, 1)) + bias_weight2 * torch.matmul(view1, view1.transpose(0, 1)) # b*b
    total_score = torch.exp(total_score / temperature).sum(dim=1)

    na_loss = pos_score / total_score + 10e-6

    na_loss = -torch.log(na_loss)
    na_loss = torch.mean(na_loss)
    return na_loss

def DebiasInfoNCElightccfui(view1, view2, temperature: float, beta: float):
    """
    Args:
        view1: (torch.Tensor - N x D)
        view2: (torch.Tensor - N x D)
        temperature: float
        b_cos (bool)

    Return: Average InfoNCE Loss
    """
    view1 = torch.nn.functional.normalize(view1)
    view2 = torch.nn.functional.normalize(view2)

    pos_score = (view1 * view2).sum(dim=-1)  # batch个分数
    pos_score = torch.exp(pos_score / temperature)

    bias_weight1 = pow(1 - torch.nn.functional.normalize(torch.matmul(view1, view2.transpose(0, 1))), beta).detach()

    total_score = bias_weight1 * torch.matmul(view1, view2.transpose(0, 1))
    total_score = torch.exp(total_score / temperature).sum(dim=1)

    na_loss = pos_score / total_score + 10e-6

    na_loss = -torch.log(na_loss)
    na_loss = torch.mean(na_loss)
    return na_loss



    # pos_score = (view1 @ view2.T) / temperature
    # # bias_weight = pow(1 - F.sigmoid(view1 @ view2.T), beta)
    # bias_weight = pow(1 - 0.5 * (F.cosine_similarity(view1.unsqueeze(1), view2.unsqueeze(0), dim=-1) + 1), beta).detach()
    # bias_weight = bias_weight.fill_diagonal_(1)
    # score = torch.diag(F.log_softmax(torch.mul(bias_weight, pos_score), dim=1))
    # return -score.mean()

def DebiasGAInfoNCE(view1, view2, temperature: float, beta: float, b_cos: bool = True):
    """
    Args:
        view1: (torch.Tensor - N x D)
        view2: (torch.Tensor - N x D)
        temperature: float
        b_cos (bool)

    Return: Average InfoNCE Loss
    """
    if b_cos:
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)

    pos_score = (view1 @ view2.T) / temperature
    bias_weight = pow(1 - F.sigmoid(view1 @ view2.T), beta) + 1
    diag_mat = bias_weight.clone().fill_diagonal_(0)
    bias_weight = bias_weight - diag_mat + torch.ones_like(bias_weight).fill_diagonal_(0)
    score = torch.diag(F.log_softmax(torch.mul(bias_weight, pos_score), dim=1))
    return -score.mean()


#this version is from recbole
def info_nce(z_i, z_j, temp, batch_size, sim='dot'):
    """
    We do not sample negative examples explicitly.
    Instead, given a positive pair, similar to (Chen et al., 2017), we treat the other 2(N − 1) augmented examples within a minibatch as negative examples.
    """
    def mask_correlated_samples(batch_size):
        N = 2 * batch_size
        mask = torch.ones((N, N), dtype=bool)
        mask = mask.fill_diagonal_(0)
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        return mask

    N = 2 * batch_size

    z = torch.cat((z_i, z_j), dim=0)

    if sim == 'cos':
        sim = nn.functional.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=2) / temp
    elif sim == 'dot':
        sim = torch.mm(z, z.T) / temp

    sim_i_j = torch.diag(sim, batch_size)
    sim_j_i = torch.diag(sim, -batch_size)

    positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)

    mask = mask_correlated_samples(batch_size)

    negative_samples = sim[mask].reshape(N, -1)

    labels = torch.zeros(N).to(positive_samples.device).long()
    logits = torch.cat((positive_samples, negative_samples), dim=1)
    return F.cross_entropy(logits, labels)


def kl_divergence(p_logit, q_logit):
    p = F.softmax(p_logit, dim=-1)
    kl = torch.sum(p * (F.log_softmax(p_logit, dim=-1) - F.log_softmax(q_logit, dim=-1)), 1)
    return torch.mean(kl)

