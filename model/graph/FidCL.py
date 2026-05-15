import torch
import torch.nn as nn
import torch.nn.functional as F
from base.graph_recommender import GraphRecommender
from util.sampler import next_batch_pairwise
from base.torch_interface import TorchGraphInterface
from util.loss_torch import bpr_loss, l2_reg_loss, InfoNCE, DebiasInfoNCE, DebiasInfoNCElightccf
import numpy as np
import nni

# Paper: Are graph augmentations necessary? simple graph contrastive learning for recommendation. SIGIR'22


class FidCL(GraphRecommender):
    def __init__(self, conf, training_set, test_set):
        super(FidCL, self).__init__(conf, training_set, test_set)
        args = self.config['FidCL']

        self.usenni = args['usenni']
        if self.usenni:
            print('-------------------Using NNI-------------------')
            params = nni.get_next_parameter()
            # for key in params:
            #
            #     setattr(args, key, params[key]) # args.key = params[key]
            self.cl_rate = float(params['cl_rate'])
            self.acl_rate = float(params['acl_rate'])
            self.ui_cl_rate = float(params['ui_cl_rate'])
            self.beta = float(params['beta'])

            self.tau = float(params['tau'])
            self.ku = int(params['ku'])
            self.ki = int(params['ki'])
            self.eps = float(args['eps'])
            self.n_layers = int(args['n_layers'])


        else:
            self.cl_rate = float(args['cl_rate'])
            self.acl_rate = float(args['acl_rate'])
            self.ui_cl_rate = float(args['ui_cl_rate'])
            self.beta = float(args['beta'])

            self.tau = float(args['tau'])
            self.ku = int(args['ku'])
            self.ki = int(args['ki'])
            self.eps = float(args['eps'])
            self.n_layers = int(args['n_layers'])


    #     self.cl_rate = float(args['lambda'])
    #     self.eps = float(args['eps'])
    #     self.n_layers = int(args['n_layers'])
    #     self.model = SimGCL_Encoder(self.data, self.emb_size, self.eps, self.n_layers)
        self.model = SimGCL_Encoder_Anchor(self.data, self.emb_size, self.eps, self.n_layers, self.ku, self.ki)

    def train(self):
        # print("lr = ", self.lRate, 'cl_rate = ', self.cl_rate, 'acl_rate = ', self.acl_rate, 'lowrank_rate = ', self.lowrank_rate, 'tau = ', self.tau, 'usenni = ', self.usenni)
        print("lr = ", self.lRate, 'cl_rate = ', self.cl_rate, 'acl_rate = ', self.acl_rate, 'ui_cl_rate = ', self.ui_cl_rate, 'beta = ', self.beta, 'ku = ', self.ku, 'ki = ', self.ki, 'tau = ', self.tau, 'usenni = ', self.usenni)
        model = self.model.cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
        for epoch in range(self.maxEpoch):
            for n, batch in enumerate(next_batch_pairwise(self.data, self.batch_size)):
                user_idx, pos_idx, neg_idx = batch

                rec_user_emb, rec_item_emb, rec_u_anchor, rec_u_anchor_1, rec_i_anchor, rec_i_anchor_1 = model()
                user_emb, pos_item_emb, neg_item_emb = rec_user_emb[user_idx], rec_item_emb[pos_idx], rec_item_emb[neg_idx]
                rec_loss = bpr_loss(user_emb, pos_item_emb, neg_item_emb)

                ui_cl_loss = self.ui_cl_rate * DebiasInfoNCE(user_emb, pos_item_emb, self.tau, self.beta)

                u_anchor = torch.mm(F.softmax(rec_u_anchor[user_idx], dim=1), rec_u_anchor_1)
                i_anchor = torch.mm(F.softmax(rec_i_anchor[pos_idx], dim=1), rec_i_anchor_1)
                anchor_cl_loss = self.cal_anchor_loss_mf(user_emb, pos_item_emb, u_anchor, i_anchor)


                cl_loss = self.cl_rate * self.cal_cl_loss([user_idx,pos_idx])
                batch_loss = rec_loss + l2_reg_loss(self.reg, user_emb, pos_item_emb) + cl_loss + anchor_cl_loss + ui_cl_loss
                # Backward and optimize
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                if n % 100==0 and n>0:
                    print('training:', epoch + 1, 'batch', n, 'rec_loss:', rec_loss.item(), 'cl_loss: ', cl_loss.item(), 'ui_cl_loss: ', ui_cl_loss.item(), 'anchor_cl_loss: ', anchor_cl_loss.item())
            with torch.no_grad():
                self.user_emb, self.item_emb, _, _, _, _ = self.model()
            self.fast_evaluation(epoch)
        self.user_emb, self.item_emb = self.best_user_emb, self.best_item_emb
        np.savetxt('./savemodel/yelp2018/FidCL_useremb.csv', self.user_emb.cpu().detach().numpy(), delimiter=',')
        np.savetxt('./savemodel/yelp2018/FidCL_itememb.csv', self.item_emb.cpu().detach().numpy(), delimiter=',')

    def cal_cl_loss(self, idx):

        pass


    def cal_anchor_loss_mf(self, u_emb, i_emb, u_anchor, i_anchor):

        pass



    def save(self):
        with torch.no_grad():
            self.best_user_emb, self.best_item_emb, _, _, _, _ = self.model.forward()

    def predict(self, u):
        u = self.data.get_user_id(u)
        score = torch.matmul(self.user_emb[u], self.item_emb.transpose(0, 1))
        return score.cpu().numpy()


class SimGCL_Encoder_Anchor(nn.Module):
    def __init__(self, data, emb_size, eps, n_layers, ku, ki):
        super(SimGCL_Encoder_Anchor, self).__init__()
        self.data = data
        self.eps = eps
        self.emb_size = emb_size
        self.n_layers = n_layers
        self.ku = ku
        self.ki = ki
        self.norm_adj = data.norm_adj
        self.embedding_dict = self._init_model()
        self.sparse_norm_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(self.norm_adj).cuda()

    def _init_model(self):
        initializer = nn.init.xavier_uniform_
        embedding_dict = nn.ParameterDict({
            'user_emb': nn.Parameter(initializer(torch.empty(self.data.user_num, self.emb_size))),
            'item_emb': nn.Parameter(initializer(torch.empty(self.data.item_num, self.emb_size))),
            'user_anchor_1': nn.Parameter(initializer(torch.empty(self.data.user_num, self.ku))),
            'user_anchor_2': nn.Parameter(initializer(torch.empty(self.ku, self.emb_size))),
            'item_anchor_1': nn.Parameter(initializer(torch.empty(self.data.item_num, self.ki))),
            'item_anchor_2': nn.Parameter(initializer(torch.empty(self.ki, self.emb_size)))
        })
        return embedding_dict

    def forward(self, perturbed=False):
        ego_embeddings = torch.cat([self.embedding_dict['user_emb'], self.embedding_dict['item_emb']], 0)
        all_embeddings = []
        for k in range(self.n_layers):
            ego_embeddings = torch.sparse.mm(self.sparse_norm_adj, ego_embeddings)
            if perturbed:
                random_noise = torch.rand_like(ego_embeddings).cuda()
                ego_embeddings += torch.sign(ego_embeddings) * F.normalize(random_noise, dim=-1) * self.eps
            all_embeddings.append(ego_embeddings)
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = torch.mean(all_embeddings, dim=1)
        user_all_embeddings, item_all_embeddings = torch.split(all_embeddings, [self.data.user_num, self.data.item_num])
        return user_all_embeddings, item_all_embeddings, self.embedding_dict['user_anchor_1'], self.embedding_dict['user_anchor_2'], self.embedding_dict['item_anchor_1'], self.embedding_dict['item_anchor_2']

