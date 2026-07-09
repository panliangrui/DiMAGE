import enum
import re
# from symbol import testlist_star_expr
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.autograd import Variable
import torchvision.transforms.functional as VF
from torchvision import transforms
import os
import pandas as pd
from sklearn.model_selection import KFold

import sys, argparse, os, copy, itertools, glob, datetime
import pandas as pd
import numpy as np
from sklearn.utils import shuffle
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_fscore_support, classification_report
from sklearn.datasets import load_svmlight_file
from collections import OrderedDict
from torch.utils.data import Dataset
# import redis
import pickle
import time
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, \
    roc_auc_score, roc_curve
import random
import torch.backends.cudnn as cudnn
import json

torch.multiprocessing.set_sharing_strategy('file_system')
import os
from Opt.lookahead import Lookahead
from Opt.radam import RAdam
from torch.cuda.amp import GradScaler, autocast
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
import math
import torch.nn.functional as F
import h5py


def tripleloss(golabal, p_center, nc_center):
    golabal = golabal.squeeze(0)
    n_globallesionrepresente, _ = golabal.shape
    p_center = p_center.repeat(n_globallesionrepresente, 1)
    nc_center = nc_center.repeat(n_globallesionrepresente, 1)

    triple_loss = nn.TripletMarginWithDistanceLoss(distance_function=lambda x, y: 1.0 - F.cosine_similarity(x, y),
                                                   margin=1)

    loss = triple_loss(golabal, p_center, nc_center)

    return loss

def adjust_learning_rate(optimizer, epoch, cfg):
    """Decay the learning rate with half-cycle cosine after warmup"""
    if epoch < 5:
        lr = cfg.lr * epoch / 5
    else:
        lr = cfg.min_lr + (cfg.lr - cfg.min_lr) * 0.5 * \
            (1. + math.cos(math.pi * (epoch - cfg.warmup_epoch) / (cfg.train_epoch - cfg.warmup_epoch)))
    for param_group in optimizer.param_groups:
        if "lr_scale" in param_group:
            param_group["lr"] = lr * param_group["lr_scale"]
        else:
            param_group["lr"] = lr
    return lr

def set_seed(seed):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False


def build_h5_path(file_value, graph_dir):
    """
    根据 CSV 第一列内容构建 h5 路径。

    支持以下形式：
    1. 281683.h5
    2. 281683
    3. K:\\liver_ai\\graph_multi_view\\281683.h5
    """
    file_value = str(file_value)

    if os.path.isabs(file_value) and os.path.exists(file_value):
        return file_value

    file_name = os.path.basename(file_value)
    if not file_name.lower().endswith(".h5"):
        file_name = file_name + ".h5"

    return os.path.join(graph_dir, file_name)


def sample_patches(feats, max_patches=0):
    """
    对 patch token 做随机采样，控制 IBMIL 显存。
    max_patches <= 0 表示不采样。
    """
    if max_patches is None or max_patches <= 0:
        return feats

    n = feats.shape[0]
    if n <= max_patches:
        return feats

    idx = np.random.choice(np.arange(n), size=max_patches, replace=False)
    idx = np.sort(idx)
    return feats[idx]


def pad_feature_dim(feats, target_dim):
    """
    将特征最后一维 padding 到 target_dim。
    用于 concat 模式：
    x_conch: [N, 768] -> [N, 1536]
    x_gigapath: [M, 1536]
    然后沿实例维拼接。
    """
    if feats.shape[1] == target_dim:
        return feats

    if feats.shape[1] > target_dim:
        return feats[:, :target_dim]

    pad_width = target_dim - feats.shape[1]
    pad = np.zeros((feats.shape[0], pad_width), dtype=feats.dtype)
    return np.concatenate([feats, pad], axis=1)
class BagDataset(Dataset):
    def __init__(self, train_path, args) -> None:
        super().__init__()
        self.train_path = train_path.reset_index(drop=True)
        self.args = args

    def get_bag_feats(self, row, args):
        h5_path = build_h5_path(row.iloc[0], args.graph_dir)

        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"找不到图特征文件: {h5_path}")

        with h5py.File(h5_path, "r") as hf:
            if args.feature_view == "gigapath":
                feats = hf["x_gigapath"][:].astype(np.float32)

            elif args.feature_view == "conch":
                feats = hf["x_conch"][:].astype(np.float32)

            elif args.feature_view == "concat":
                x_conch = hf["x_conch"][:].astype(np.float32)
                x_gigapath = hf["x_gigapath"][:].astype(np.float32)

                x_conch = pad_feature_dim(x_conch, target_dim=1536)
                x_gigapath = pad_feature_dim(x_gigapath, target_dim=1536)

                # 先分别采样，避免某一视图 token 过多
                if args.max_patches > 0:
                    half = max(1, args.max_patches // 2)
                    x_conch = sample_patches(x_conch, half)
                    x_gigapath = sample_patches(x_gigapath, half)

                feats = np.concatenate([x_conch, x_gigapath], axis=0)

            else:
                raise ValueError(f"未知 feature_view: {args.feature_view}")

        if args.feature_view != "concat":
            feats = sample_patches(feats, args.max_patches)

        # 构造 one-hot / multi-label 格式标签，与原 IBMIL 代码保持一致
        label = np.zeros(args.num_classes, dtype=np.float32)

        # 默认第二列是 label；如果存在 label 列，优先使用 label 列
        if "label" in row.index:
            y = row["label"]
        else:
            y = row.iloc[1]

        if args.num_classes == 1:
            label[0] = float(y)
        else:
            y = int(y)
            if y <= len(label) - 1:
                label[y] = 1.0

        label = torch.from_numpy(label).float()
        feats = torch.from_numpy(feats).float()

        return label, feats

    def __getitem__(self, idx):
        label, feats = self.get_bag_feats(self.train_path.iloc[idx], self.args)
        return label, feats

    def __len__(self):
        return len(self.train_path)




def train(train_df, milnet, criterion, optimizer, args, log_path,epoch):
    milnet.train()
    total_loss = 0
    atten_max = 0
    atten_min = 0
    atten_mean = 0
    scaler = GradScaler()

    for i, (bag_label, bag_feats) in enumerate(train_df):
        torch.cuda.empty_cache()
        bag_label = bag_label.to(device)#.cuda()
        bag_feats = bag_feats.to(device)#.cuda()
        # bag_feats = bag_feats.view(-1, args.feats_size)  # n x feat_dim
        torch.cuda.empty_cache()
        # print(bag_feats.shape)
        optimizer.zero_grad()

        with autocast():
            if torch.argmax(bag_label) == 0:
                bag_prediction, A, H, p_center, nc_center, lesion = milnet(bag_feats, bag_mode='normal')

            else:
                bag_prediction, A, H, p_center, nc_center, lesion = milnet(bag_feats, bag_mode='abnormal')
            
            bag_loss = criterion(bag_prediction.view(1, -1), bag_label.view(1, -1))
            if epoch < args.epoch_des:
                total_loss = bag_loss
                sys.stdout.write('\r Training bag [%d/%d] bag loss: %.4f  total loss: %.4f' % \
                                 (i, len(train_df), bag_loss.item(), total_loss.item()))
            else:
                lesion_norm = lesion.squeeze(0)
                lesion_norm = torch.nn.functional.normalize(lesion_norm)
                eye = torch.eye(args.num_les, device=device)
                div_loss = -torch.logdet(lesion_norm @ lesion_norm.T + 1e-10 * eye)
                # print(div_loss)
                sim_loss = tripleloss(lesion, p_center, nc_center)
                total_loss = bag_loss + 0.1 * div_loss + 0.1 * sim_loss
                sys.stdout.write(
                    '\r Training bag [%d/%d] bag loss: %.4f   sim_loss: %.4f  div loss: %.4f  total loss: %.4f' % \
                    (i, len(train_df), bag_loss.item(), sim_loss.item(), div_loss.item(), total_loss.item()))
                

        torch.cuda.empty_cache()
        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()
        # loss.backward()
        # optimizer.step()
        # total_loss = total_loss + loss.item()

        # if args.c_path:
        #     attention = output['A']
        #     atten_max = atten_max + attention.max().item()
        #     atten_min = atten_min + attention.min().item()
        #     atten_mean = atten_mean + attention.mean().item()
        #     sys.stdout.write('\r Training bag [%d/%d] bag loss: %.4f attention max:%.4f, min:%.4f, mean:%.4f'
        #                      % (i, len(train_df), loss.item(), attention.max().item(), attention.min().item(),
        #                         attention.mean().item()))

        # else:
            

    if args.c_path:
        atten_max = atten_max / len(train_df)
        atten_min = atten_min / len(train_df)
        atten_mean = atten_mean / len(train_df)
        with open(log_path, 'a+') as log_txt:
            log_txt.write('\n atten_max' + str(atten_max))
            log_txt.write('\n atten_min' + str(atten_min))
            log_txt.write('\n atten_mean' + str(atten_mean))
    return total_loss / len(train_df)


def test(test_df, milnet, criterion, optimizer, args, log_path, epoch):
    milnet.eval()
    total_loss = 0
    test_labels = []
    test_predictions = []
    Tensor = torch.cuda.FloatTensor
    with torch.no_grad():
        for i, (bag_label, bag_feats) in enumerate(test_df):
            torch.cuda.empty_cache()
            label = bag_label.numpy()
            bag_label = bag_label.to(device)#.cuda()
            bag_feats = bag_feats.to(device)#.cuda()
            # bag_feats = bag_feats.view(-1, args.feats_size)
            torch.cuda.empty_cache()
            
            bag_prediction, A, H = milnet(bag_feats)
            max_prediction = bag_prediction
            loss = criterion(bag_prediction.view(1, -1), bag_label.view(1, -1))
            total_loss = total_loss + loss.item()
            test_labels.extend(label)
            if args.average:  # notice args.average here
                test_predictions.extend([(0.5 * torch.sigmoid(max_prediction) + 0.5 * torch.sigmoid(
                    bag_prediction)).squeeze().cpu().numpy()])

            else:
                test_predictions.extend([(0.0 * torch.sigmoid(max_prediction) + 1.0 * torch.sigmoid(
                    bag_prediction)).squeeze().cpu().numpy()])
    test_labels = np.array(test_labels)
    test_predictions = np.array(test_predictions)

    auc_value, _, thresholds_optimal = multi_label_roc(test_labels, test_predictions, args.num_classes, pos_label=1)
    with open(log_path, 'a+') as log_txt:
        log_txt.write('\n *****************Threshold by optimal*****************')
    if args.num_classes == 1:
        class_prediction_bag = copy.deepcopy(test_predictions)
        class_prediction_bag[test_predictions >= thresholds_optimal[0]] = 1
        class_prediction_bag[test_predictions < thresholds_optimal[0]] = 0
        test_predictions = class_prediction_bag
        test_labels = np.squeeze(test_labels)
        print(confusion_matrix(test_labels, test_predictions))
        info = confusion_matrix(test_labels, test_predictions)
        with open(log_path, 'a+') as log_txt:
            log_txt.write('\n' + str(info))

    else:
        for i in range(args.num_classes):
            class_prediction_bag = copy.deepcopy(test_predictions[:, i])
            class_prediction_bag[test_predictions[:, i] >= thresholds_optimal[i]] = 1
            class_prediction_bag[test_predictions[:, i] < thresholds_optimal[i]] = 0
            test_predictions[:, i] = class_prediction_bag
            print(confusion_matrix(test_labels[:, i], test_predictions[:, i]))
            info = confusion_matrix(test_labels[:, i], test_predictions[:, i])
            with open(log_path, 'a+') as log_txt:
                log_txt.write('\n' + str(info))
    bag_score = 0
    # average acc of all labels
    for i in range(0, len(test_df)):
        bag_score = np.array_equal(test_labels[i], test_predictions[i]) + bag_score
    avg_score = bag_score / len(test_df)  # ACC
    test_predictions = test_predictions.astype(np.float32)
    test_labels = test_labels.astype(np.float32)  # 如果它也是 float16
    cls_report = classification_report(test_labels, test_predictions, digits=4)

    # print(confusion_matrix(test_labels,test_predictions))
    print('\n multi-label Accuracy:{:.2f}, AUC:{:.2f}'.format(avg_score * 100, sum(auc_value) / len(auc_value) * 100))
    print('\n', cls_report)
    with open(log_path, 'a+') as log_txt:
        log_txt.write('\n  multi-label Accuracy:{:.2f}, AUC:{:.2f}'.format(avg_score * 100,
                                                                           sum(auc_value) / len(auc_value) * 100))
        log_txt.write('\n' + cls_report)

    return total_loss / len(test_df), avg_score, auc_value, thresholds_optimal


def multi_label_roc(labels, predictions, num_classes, pos_label=1):
    fprs = []
    tprs = []
    thresholds = []
    thresholds_optimal = []
    aucs = []
    if len(predictions.shape) == 1:
        predictions = predictions[:, None]
    for c in range(0, num_classes):
        label = labels[:, c]
        if sum(label) == 0:
            continue
        prediction = predictions[:, c]
        fpr, tpr, threshold = roc_curve(label, prediction, pos_label=1)
        fpr_optimal, tpr_optimal, threshold_optimal = optimal_thresh(fpr, tpr, threshold)
        c_auc = roc_auc_score(label, prediction)
        aucs.append(c_auc)
        thresholds.append(threshold)
        thresholds_optimal.append(threshold_optimal)
    return aucs, thresholds, thresholds_optimal


def optimal_thresh(fpr, tpr, thresholds, p=0):
    loss = (fpr - tpr) - p * tpr / (fpr + tpr + 1)
    idx = np.argmin(loss, axis=0)
    return fpr[idx], tpr[idx], thresholds[idx]


def main():
    parser = argparse.ArgumentParser(description='Train IBMIL for TransMIL')
    parser.add_argument('--num_classes', default=2, type=int, help='Number of output classes [2]')
    parser.add_argument('--feats_size', default=1536, type=int, help='Dimension of the feature size [512]')
    parser.add_argument('--lr', default=0.0001, type=float, help='Initial learning rate [0.0002]')
    parser.add_argument('--num_epochs', default=200, type=int, help='Number of total training epochs [40|200]')
    parser.add_argument('--gpu_index', type=int, nargs='+', default=(0,), help='GPU ID(s) [0]')
    parser.add_argument('--gpu', type=str, default='3')
    parser.add_argument('--weight_decay', default=1e-4, type=float, help='Weight decay [5e-3]')
    parser.add_argument('--weight_decay_conf', default=1e-4, type=float, help='Weight decay [5e-3]')
    parser.add_argument('--dataset', default='hnnh', type=str, help='Dataset folder name')
    # parser.add_argument('--datasets', default='xiangya2', type=str, help='Dataset folder name')
    parser.add_argument('--split', default=0.2, type=float, help='Training/Validation split [0.2]')
    parser.add_argument('--model', default='dgrmil', type=str, help='MIL model [dsmil]')
    parser.add_argument('--dropout_patch', default=0, type=float, help='Patch dropout rate [0]')
    parser.add_argument('--dropout_node', default=0, type=float, help='Bag classifier dropout rate [0]')
    parser.add_argument('--non_linearity', default=0, type=float, help='Additional nonlinear operation [0]')
    parser.add_argument('--average', type=bool, default=True,
                        help='Average the score of max-pooling and bag aggregating')
    parser.add_argument('--seed', default=None, type=int, help='seed for initializing training. ')
    parser.add_argument('--agg', type=str, help='which agg')
    parser.add_argument('--c_path', nargs='+',
                        default=None, type=str,
                        help='directory to confounders') #'./datasets_deconf/STAS/train_bag_cls_agnostic_feats_proto_8_transmil.npy'
    # parser.add_argument('--dir', type=str,help='directory to save logs')
    # for ablations only
    parser.add_argument('--num_les', default=3, type=int, help='number of representation for normal/lesion')
    parser.add_argument('--c_learn', action='store_true', help='learn confounder or not')
    parser.add_argument('--c_dim', default=128, type=int, help='Dimension of the projected confounders')
    parser.add_argument('--freeze_epoch', default=999, type=int,
                        help='freeze confounders during this many epoch from the start')
    parser.add_argument('--c_merge', type=str, default='cat', help='cat or add or sub')
    parser.add_argument('--L', default=512, type=int)
    parser.add_argument('--epoch_des', default=10, type=int, help='turn on neg pos descrimination')
    parser.add_argument("--graph_dir", default=r"Z:\liver_ai\graph_multi_view", type=str, help="多视图 h5 图文件目录")
    parser.add_argument("--feature_view", default="gigapath", choices=["gigapath", "conch", "concat"],
                        help="IBMIL 输入使用哪个视图")
    parser.add_argument("--max_patches", default=200000, type=int,
                        help="每张 WSI 最多使用多少个 patch token；<=0 表示不采样")

    args = parser.parse_args()
    # assert args.model == 'transmil'

    # logger
    arg_dict = vars(args)
    dict_json = json.dumps(arg_dict)
    if args.c_path:
        save_path = os.path.join('deconf', datetime.date.today().strftime("%m%d%Y"),
                                 str(args.dataset) + '_' + str(args.model) + '_' + str(args.agg) + '_c_path')
    else:
        save_path = os.path.join('baseline_hnnh', datetime.date.today().strftime("%m%d%Y"),
                                 str(args.dataset) + '_' + str(args.model) + '_' + str(args.agg) + '_fulltune')
    run = len(glob.glob(os.path.join(save_path, '*')))
    save_path = os.path.join(save_path, str(run))
    os.makedirs(save_path, exist_ok=True)
    save_file = save_path + '/config.json'
    with open(save_file, 'w+') as f:
        f.write(dict_json)
    log_path = save_path + '/log.txt'

    # seed
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
    '''
    model 
    1. set require_grad    
    2. choose model and set the trainable params 
    3. load init
    '''

    # bags_csv = os.path.join('datasets', args.dataset, args.dataset+'_off.csv') #offical train test
    bags_csv = os.path.join('datasets_csv', args.dataset + '_with_labels_5fold.csv')
    bags_path = pd.read_csv(bags_csv)
    # train_path = bags_path.iloc[0:850, :]
    # test_path = bags_path.iloc[850:, :]
    loss_weight = torch.tensor([[1]]).to(device)#.cuda()

    # 遍历每个折数进行训练
    for fold in range(5):
        with open(log_path, 'a+') as log_txt:
            info = '\n' + 'Fold at: ' + str(fold) + '\n'
            log_txt.write(info)
        print('Fold at: '+ str(fold))
        train_path = (bags_path[bags_path['Fold'] != fold]).drop(columns=['Fold'])
        test_path = (bags_path[bags_path['Fold'] == fold]).drop(columns=['Fold'])
    # from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
    #
    # skf = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=42) #StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # X = bags_path['path']#.index
    # y = bags_path['label']  # 假设你有 label 列
    #
    # for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y)):
    #     with open(log_path, 'a+') as log_txt:
    #         info = '\n' + 'Fold at: ' + str(fold) + '\n'
    #         log_txt.write(info)
    #     print('Fold at: '+ str(fold))
    #     # train_path = (bags_path[bags_path['Fold'] != fold]).drop(columns=['Fold'])
    #     # test_path = (bags_path[bags_path['Fold'] == fold]).drop(columns=['Fold'])
    #     train_path = bags_path.loc[tr_idx].reset_index(drop=True)
    #     test_path = bags_path.loc[te_idx].reset_index(drop=True)
    #
    #     file_name = f'fold{fold}_train.csv'
    #     full_path = os.path.join(save_path, file_name)
    #     train_path.to_csv(full_path, index=False)
    #
    #     file_name1 = f'fold{fold}_val.csv'
    #     full_path1 = os.path.join(save_path, file_name1)
    #     test_path.to_csv(full_path1, index=False)
    #     print(f"Fold {fold} — train: {len(train_path)}, val: {len(test_path)}")
    #     fold += 1

        trainset = BagDataset(train_path, args)
        train_loader = DataLoader(trainset, 1, shuffle=True, num_workers=8)
        testset = BagDataset(test_path, args)
        test_loader = DataLoader(testset, 1, shuffle=False, num_workers=8)

        '''
            model 
            1. set require_grad    
            2. choose model and set the trainable params 
            3. load init
            '''
        from Models.dgrmil import DGRMIL

        milnet = DGRMIL(args.feats_size, num_classes=args.num_classes, L=args.L, n_lesion=args.num_les,
                        dropout_node=args.dropout_node, dropout_patch=args.dropout_patch).to(device)

        for name, _ in milnet.named_parameters():
            print('Training {}'.format(name))
            with open(log_path, 'a+') as log_txt:
                log_txt.write('\n Training {}'.format(name))

        # sanity check begins here
        print('*******sanity check *********')
        for k, v in milnet.named_parameters():
            if v.requires_grad == True:
                print(k)

        # loss, optim, schduler
        if args.num_classes ==2:
            criterion = nn.BCEWithLogitsLoss()
        else:
            criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        original_params = []
        confounder_parms = []
        for pname, p in milnet.named_parameters():
            if ('confounder' in pname):
                confounder_parms += [p]
                print('confounders:', pname)
            else:
                original_params += [p]

        print('lood ahead optimizer in dgrmil....')
        from torch.optim import RAdam
        from torch_optimizer import Lookahead  # 需 pip install torch-optimizer
        base_optimizer = RAdam([
            {'params': original_params},
            {'params': confounder_parms, ' weight_decay': 0.0001},
        ],
            lr=0.0001,
            weight_decay=0.00001)
        optimizer = Lookahead(base_optimizer)
        
        # optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, milnet.parameters()),
        #                              lr=args.lr, betas=(0.5, 0.9),
        #                              weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.num_epochs, 0.000005)

        best_score = 0

        # ### test only
        # if args.test:
        #     epoch = args.num_epochs-1
        #     test_loss_bag, avg_score, aucs, thresholds_optimal = test(test_loader, milnet, criterion, optimizer, args, log_path, epoch)

        #     train_loss_bag = 0
        #     if args.dataset=='TCGA-lung':
        #         print('\r Epoch [%d/%d] train loss: %.4f test loss: %.4f, average score: %.4f, auc_LUAD: %.4f, auc_LUSC: %.4f' %
        #               (epoch, args.num_epochs, train_loss_bag, test_loss_bag, avg_score, aucs[0], aucs[1]))
        #     else:
        #         print('\r Epoch [%d/%d] train loss: %.4f test loss: %.4f, average score: %.4f, AUC: ' %
        #               (epoch, args.num_epochs, train_loss_bag, test_loss_bag, avg_score) + '|'.join('class-{}>>{}'.format(*k) for k in enumerate(aucs)))

        #     if args.model == 'dsmil':
        #         if  args.agg  == 'tcga':
        #             load_path = 'test/weights/aggregator.pth'
        #         elif  args.agg  == 'c16':
        #             load_path = 'test-c16/weights/aggregator.pth'
        #         else:
        #             raise NotImplementedError

        #     elif args.model == 'abmil':
        #         if args.agg  == 'tcga':
        #             load_path = 'pretrained_weights/abmil_tcgapretrained.pth' # load c-16 pretrain for adaption
        #         elif args.agg  == 'c16':
        #             load_path = 'pretrained_weights/abmil_c16pretrained.pth'   # load tcga pretrain for adaption
        #         else:
        #             raise NotImplementedError
        #     state_dict_weights = torch.load(load_path)
        #     print('Loading model:{} with {}'.format(args.model, load_path))
        #     with open(log_path,'a+') as log_txt:
        #         log_txt.write('\n loading init from:'+str(load_path))
        #     msg = milnet.load_state_dict(state_dict_weights, strict=False)
        #     print('Missing these:', msg.missing_keys)
        #     test_loss_bag, avg_score, aucs, thresholds_optimal = test(test_loader, milnet, criterion, optimizer, args, log_path, epoch)
        #     if args.dataset=='TCGA-lung':
        #         print('\r Epoch [%d/%d] train loss: %.4f test loss: %.4f, average score: %.4f, auc_LUAD: %.4f, auc_LUSC: %.4f' %
        #               (epoch, args.num_epochs, train_loss_bag, test_loss_bag, avg_score, aucs[0], aucs[1]))
        #     else:
        #         print('\r Epoch [%d/%d] train loss: %.4f test loss: %.4f, average score: %.4f, AUC: ' %
        #               (epoch, args.num_epochs, train_loss_bag, test_loss_bag, avg_score) + '|'.join('class-{}>>{}'.format(*k) for k in enumerate(aucs)))
        #     sys.exit()

        for epoch in range(1, args.num_epochs):
            start_time = time.time()
            train_loss_bag = train(train_loader, milnet, criterion, optimizer, args, log_path,epoch)  # iterate all bags
            print('epoch time:{}'.format(time.time() - start_time))
            test_loss_bag, avg_score, aucs, thresholds_optimal = test(test_loader, milnet, criterion, optimizer, args,
                                                                      log_path, epoch)

            info = 'Epoch [%d/%d] train loss: %.4f test loss: %.4f, average score: %.4f, AUC: ' % (
            epoch, args.num_epochs, train_loss_bag, test_loss_bag, avg_score) + '|'.join(
                'class-{}>>{}'.format(*k) for k in enumerate(aucs)) + '\n'
            with open(log_path, 'a+') as log_txt:
                log_txt.write(info)
            print('\r Epoch [%d/%d] train loss: %.4f test loss: %.4f, average score: %.4f, AUC: ' %
                  (epoch, args.num_epochs, train_loss_bag, test_loss_bag, avg_score) + '|'.join(
                'class-{}>>{}'.format(*k) for k in enumerate(aucs)))
            if args.model != 'transmil':
                scheduler.step()
            current_score = (sum(aucs) + avg_score) / 2
            if current_score >= best_score:
                best_score = current_score
                save_name = os.path.join(save_path, str(run + 1) + f'_{fold}.pth')
                torch.save(milnet.state_dict(), save_name)
                with open(log_path, 'a+') as log_txt:
                    info = 'Best model saved at: ' + save_name + '\n'
                    log_txt.write(info)
                    info = 'Best thresholds ===>>> ' + '|'.join(
                        'class-{}>>{}'.format(*k) for k in enumerate(thresholds_optimal)) + '\n'
                    log_txt.write(info)
                print('Best model saved at: ' + save_name)
                print(
                    'Best thresholds ===>>> ' + '|'.join('class-{}>>{}'.format(*k) for k in enumerate(thresholds_optimal)))
            if epoch == args.num_epochs - 1:
                save_name = os.path.join(save_path, f'_{fold}_last.pth')
                torch.save(milnet.state_dict(), save_name)
        log_txt.close()


if __name__ == '__main__':
    main()