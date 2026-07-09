import enum
from multiprocessing import dummy
import re
# from symbol import testlist_star_expr
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.autograd import Variable
import torchvision.transforms.functional as VF
from torchvision import transforms
import torch.nn.functional as F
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
import h5py
from Models.DTFD.network import get_cam_1d

torch.autograd.set_detect_anomaly(True)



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

def trainDTFD(args, train_df, classifier, dimReduction, attention, UClassifier, optimizer0, optimizer1, epoch, \
              criterion=None, numGroup=4, total_instance=4, log_path=''):
    distill = args.distill
    # SlideNames_list, mFeat_list, Label_dict = mDATA_list
    total_loss = 0
    atten_max = 0
    atten_min = 0
    atten_mean = 0
    classifier.train()
    if not args.weight_path:
        dimReduction.train()
    else:
        dimReduction.eval()
    attention.train()
    UClassifier.train()

    instance_per_group = total_instance // numGroup

    numSlides = len(train_df)

    tIDX = list(range(numSlides))
    random.shuffle(tIDX)

    for i, (bag_label, bag_feats) in enumerate(train_df):
        torch.cuda.empty_cache()
        # if i < 265: continue
        bag_label = bag_label.cuda()
        bag_feats = bag_feats.cuda()
        bag_feats = bag_feats.view(-1, args.feats_size)  # n x feat_dim
        tslideLabel = bag_label

        slide_pseudo_feat = []
        slide_sub_preds = []
        slide_sub_labels = []

        tfeat_tensor = bag_feats

        feat_index = list(range(tfeat_tensor.shape[0]))
        random.shuffle(feat_index)
        index_chunk_list = np.array_split(np.array(feat_index), numGroup)
        index_chunk_list = [sst.tolist() for sst in index_chunk_list]

        for tindex in index_chunk_list:
            slide_sub_labels.append(tslideLabel)
            subFeat_tensor = torch.index_select(tfeat_tensor, dim=0, index=torch.LongTensor(tindex).cuda())
            tmidFeat = dimReduction(subFeat_tensor)
            tAA = attention(tmidFeat).squeeze(0)
            tattFeats = torch.einsum('ns,n->ns', tmidFeat, tAA)  ### n x fs
            tattFeat_tensor = torch.sum(tattFeats, dim=0).unsqueeze(0)  ## 1 x fs
            tPredict, bg_feat0, Att_s0 = classifier(tattFeat_tensor)  ### 1 x 2
            slide_sub_preds.append(tPredict)

            patch_pred_logits = get_cam_1d(classifier, tattFeats.unsqueeze(0)).squeeze(0)  ###  cls x n
            patch_pred_logits = torch.transpose(patch_pred_logits, 0, 1)  ## n x cls
            patch_pred_softmax = torch.sigmoid(patch_pred_logits)  ## n x cls

            _, sort_idx = torch.sort(patch_pred_softmax[:, -1], descending=True)
            topk_idx_max = sort_idx[:instance_per_group].long()
            topk_idx_min = sort_idx[-instance_per_group:].long()
            topk_idx = torch.cat([topk_idx_max, topk_idx_min], dim=0)

            MaxMin_inst_feat = tmidFeat.index_select(dim=0, index=topk_idx)  ##########################
            max_inst_feat = tmidFeat.index_select(dim=0, index=topk_idx_max)
            # af_inst_feat = tattFeat_tensor
            af_inst_feat = bg_feat0

            if distill == 'MaxMinS':
                slide_pseudo_feat.append(MaxMin_inst_feat)
            elif distill == 'MaxS':
                slide_pseudo_feat.append(max_inst_feat)
            elif distill == 'AFS':
                slide_pseudo_feat.append(af_inst_feat)

        slide_pseudo_feat = torch.cat(slide_pseudo_feat, dim=0)  ### numGroup x fs

        ## optimization for the first tier

        slide_sub_preds = torch.cat(slide_sub_preds, dim=0)  ### numGroup x fs
        slide_sub_labels = torch.cat(slide_sub_labels, dim=0)  ### numGroup
        loss0 = criterion(slide_sub_preds, slide_sub_labels).mean()
        grad_clipping = 5.0
        if optimizer0:
            optimizer0.zero_grad()
            loss0.backward(retain_graph=True)
            if not args.weight_path:
                torch.nn.utils.clip_grad_norm_(dimReduction.parameters(), grad_clipping)
            torch.nn.utils.clip_grad_norm_(attention.parameters(), grad_clipping)
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), grad_clipping)
            optimizer0.step()

        ## optimization for the second tier
        gSlidePred, bg_feat, Att_s1 = UClassifier(slide_pseudo_feat.detach())
        # gSlidePred = UClassifier(slide_pseudo_feat)
        loss1 = criterion(gSlidePred, tslideLabel).mean()
        optimizer1.zero_grad()
        loss1.backward()
        torch.nn.utils.clip_grad_norm_(UClassifier.parameters(), grad_clipping)
        optimizer1.step()
        total_loss = total_loss + loss0.item() + loss1.item()

        UAtt = Att_s1
        atten_max = atten_max + UAtt.max().item()
        atten_min = atten_min + UAtt.min().item()
        atten_mean = atten_mean + UAtt.mean().item()

        sys.stdout.write('\r Training bag [{:}/{:}] bag loss: {:.4f}, attention max:{:.5f}, min:{:.5f}, mean:{:.5f}'. \
                         format(i, len(train_df), loss0.item() + loss1.item(), UAtt.max().item(), UAtt.min().item(),
                                UAtt.mean().item()))

    atten_max = atten_max / len(train_df)
    atten_min = atten_min / len(train_df)
    atten_mean = atten_mean / len(train_df)

    with open(log_path, 'a+') as log_txt:
        log_txt.write('\n atten_max' + str(atten_max))
        log_txt.write('\n atten_min' + str(atten_min))
        log_txt.write('\n atten_mean' + str(atten_mean))

    return total_loss / len(train_df)


def testDTFD(args, test_df, classifier, dimReduction, attention, UClassifier, \
             criterion, log_path, epoch, numGroup=4, total_instance=4):
    distill = args.distill
    classifier.eval()
    attention.eval()
    dimReduction.eval()
    UClassifier.eval()

    instance_per_group = total_instance // numGroup
    gPred_0 = torch.FloatTensor().cuda()
    gt_0 = torch.LongTensor().cuda()
    gPred_1 = torch.FloatTensor().cuda()
    gt_1 = torch.LongTensor().cuda()
    total_loss = 0
    test_labels = []
    test_predictions = []
    Tensor = torch.cuda.FloatTensor
    with torch.no_grad():
        for i, (bag_label, bag_feats) in enumerate(test_df):
            torch.cuda.empty_cache()
            label = bag_label.numpy()
            bag_label = bag_label.cuda()
            bag_feats = bag_feats.cuda()
            bag_feats = bag_feats.view(-1, args.feats_size)

            tslideLabel = bag_label
            tfeat = bag_feats
            midFeat = dimReduction(tfeat)
            AA = attention(midFeat, isNorm=False).squeeze(0)  ## N
            allSlide_pred_softmax = []
            num_MeanInference = 1
            for jj in range(num_MeanInference):

                feat_index = list(range(tfeat.shape[0]))
                random.shuffle(feat_index)
                index_chunk_list = np.array_split(np.array(feat_index), numGroup)
                index_chunk_list = [sst.tolist() for sst in index_chunk_list]

                slide_d_feat = []
                slide_sub_preds = []
                slide_sub_labels = []

                for tindex in index_chunk_list:
                    slide_sub_labels.append(tslideLabel)
                    idx_tensor = torch.LongTensor(tindex).cuda()
                    tmidFeat = midFeat.index_select(dim=0, index=idx_tensor)

                    tAA = AA.index_select(dim=0, index=idx_tensor)
                    tAA = torch.softmax(tAA, dim=0)  # n
                    tattFeats = torch.einsum('ns,n->ns', tmidFeat, tAA)  ### n x fs
                    tattFeat_tensor = torch.sum(tattFeats, dim=0).unsqueeze(0)  ## 1 x fs

                    tPredict, bg_feat0, Att_s0 = classifier(tattFeat_tensor)  ### 1 x 2
                    slide_sub_preds.append(tPredict)

                    patch_pred_logits = get_cam_1d(classifier, tattFeats.unsqueeze(0)).squeeze(0)  ###  cls x n
                    patch_pred_logits = torch.transpose(patch_pred_logits, 0, 1)  ## n x cls
                    # patch_pred_softmax = torch.softmax(patch_pred_logits, dim=1)  ## n x cls
                    patch_pred_softmax = torch.sigmoid(patch_pred_logits)  ## n x cls

                    _, sort_idx = torch.sort(patch_pred_softmax[:, -1], descending=True)

                    if distill == 'MaxMinS':
                        topk_idx_max = sort_idx[:instance_per_group].long()
                        topk_idx_min = sort_idx[-instance_per_group:].long()
                        topk_idx = torch.cat([topk_idx_max, topk_idx_min], dim=0)
                        d_inst_feat = tmidFeat.index_select(dim=0, index=topk_idx)
                        slide_d_feat.append(d_inst_feat)
                    elif distill == 'MaxS':
                        topk_idx_max = sort_idx[:instance_per_group].long()
                        topk_idx = topk_idx_max
                        d_inst_feat = tmidFeat.index_select(dim=0, index=topk_idx)
                        slide_d_feat.append(d_inst_feat)
                    elif distill == 'AFS':
                        # slide_d_feat.append(tattFeat_tensor)
                        slide_d_feat.append(bg_feat0)

                slide_d_feat = torch.cat(slide_d_feat, dim=0)
                slide_sub_preds = torch.cat(slide_sub_preds, dim=0)
                slide_sub_labels = torch.cat(slide_sub_labels, dim=0)

                gPred_0 = torch.cat([gPred_0, slide_sub_preds], dim=0)
                gt_0 = torch.cat([gt_0, slide_sub_labels], dim=0)
                loss0 = criterion(slide_sub_preds, slide_sub_labels).mean()
                # test_loss0.update(loss0.item(), numGroup)

                gSlidePred, bag_feat, Att_s1 = UClassifier(slide_d_feat)
                # allSlide_pred_softmax.append(torch.softmax(gSlidePred, dim=1))
                allSlide_pred_softmax.append(torch.sigmoid(gSlidePred))  # [1,1]

            allSlide_pred_softmax = torch.cat(allSlide_pred_softmax, dim=0)
            allSlide_pred_softmax = torch.mean(allSlide_pred_softmax, dim=0).unsqueeze(0)
            gPred_1 = torch.cat([gPred_1, allSlide_pred_softmax], dim=0)
            gt_1 = torch.cat([gt_1, tslideLabel], dim=0)

            # loss1 = F.nll_loss(allSlide_pred_softmax, tslideLabel)
            loss1 = criterion(allSlide_pred_softmax, tslideLabel)
            # test_loss1.update(loss1.item(), 1)

            total_loss = total_loss + loss0.item() + loss1.item()

            sys.stdout.write('\r Testing bag [%d/%d] bag loss: %.4f' % (i, len(test_df), loss0.item()))
            sys.stdout.write('\r Testing bag [%d/%d] bag loss: %.4f' % (i, len(test_df), loss1.item()))
            test_labels.extend(label)
            test_predictions.extend([allSlide_pred_softmax.squeeze().cpu().numpy()])

    test_labels = np.array(test_labels)
    test_predictions = np.array(test_predictions)

    auc_value, _, thresholds_optimal = multi_label_roc(test_labels, test_predictions, args.num_classes, pos_label=1)
    test_predictions_ = test_predictions > 0.5
    acc = accuracy_score(test_labels, test_predictions_)
    cls_report = classification_report(test_labels, test_predictions_, digits=4)
    with open(log_path, 'a+') as log_txt:
        log_txt.write('\n *****************Threshold by 0.5*****************')
    if args.num_classes == 1:
        print('\n', confusion_matrix(test_labels, test_predictions_))
        info = confusion_matrix(test_labels, test_predictions_)
        with open(log_path, 'a+') as log_txt:
            log_txt.write('\n' + str(info))
    else:
        for i in range(args.num_classes):
            print('\n', confusion_matrix(test_labels[:, i], test_predictions_[:, i]))
            info = confusion_matrix(test_labels[:, i], test_predictions_[:, i])
            with open(log_path, 'a+') as log_txt:
                log_txt.write('\n' + str(info))
    print('Accuracy', acc)
    print('\n', cls_report)
    with open(log_path, 'a+') as log_txt:
        log_txt.write('\n Accuracy:' + str(acc))
        log_txt.write('\n' + cls_report)

    # chosing threshold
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
    cls_report = classification_report(test_labels, test_predictions, digits=4)

    # print(confusion_matrix(test_labels,test_predictions))
    print('\n dsmil-metrics: multi-label Accuracy:{:.2f}, AUC:{:.2f}'.format(avg_score * 100,
                                                                             sum(auc_value) / len(auc_value) * 100))
    print('\n', cls_report)
    with open(log_path, 'a+') as log_txt:
        log_txt.write('\n dsmil-metrics: multi-label Accuracy:{:.2f}, AUC:{:.2f}'.format(avg_score * 100,
                                                                                         sum(auc_value) / len(
                                                                                             auc_value) * 100))
        log_txt.write('\n' + cls_report)
    if epoch == args.num_epochs - 1:
        log_rep = classification_report(test_labels, test_predictions, digits=4, output_dict=True)
        with open(log_path, 'a+') as log_txt:
            log_txt.write('{:.2f},{:.2f},{:.2f},{:.2f} \n'.format(log_rep['macro avg']['precision'] * 100,
                                                                  log_rep['macro avg']['recall'] * 100, avg_score * 100,
                                                                  sum(auc_value) / len(auc_value) * 100))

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
        # print(label, prediction,label.shape, prediction.shape, labels.shape, predictions.shape)
        # dummy = []
        # for ii in range(len(prediction)):
        #     dummy.append(prediction[ii].tolist())
        # prediction = np.array(dummy)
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
    parser = argparse.ArgumentParser(description='Train IBMIL for DTFD')
    parser.add_argument('--num_classes', default=2, type=int, help='Number of output classes [2]')
    parser.add_argument('--feats_size', default=1536, type=int, help='Dimension of the feature size [512]')
    parser.add_argument('--lr', default=0.0001, type=float, help='Initial learning rate [0.0002]')
    parser.add_argument('--num_epochs', default=200, type=int, help='Number of total training epochs [40|200]')
    parser.add_argument('--gpu_index', type=int, nargs='+', default=(0,), help='GPU ID(s) [0]')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--weight_decay', default=5e-3, type=float, help='Weight decay [5e-3]')
    parser.add_argument('--dataset', default='hnnh', type=str, help='Dataset folder name')
    # parser.add_argument('--split', default=0.2, type=float, help='Training/Validation split [0.2]')
    parser.add_argument('--model', default='DTFD', type=str, help='MIL model [dsmil]')
    parser.add_argument('--dropout_patch', default=0, type=float, help='Patch dropout rate [0]')
    parser.add_argument('--dropout_node', default=0, type=float, help='Bag classifier dropout rate [0]')
    parser.add_argument('--non_linearity', default=0, type=float, help='Additional nonlinear operation [0]')
    parser.add_argument('--average', type=bool, default=True,
                        help='Average the score of max-pooling and bag aggregating')
    parser.add_argument('--test', action='store_true', help='Test only')
    parser.add_argument('--seed', default=None, type=int,
                        help='seed for initializing training. ')
    # parser.add_argument('--dir', type=str,help='directory to save logs')
    parser.add_argument('--agg', type=str, help='which agg')
    parser.add_argument('--dir', type=str, help='directory to save logs')
    parser.add_argument('--static', type=int, nargs='+', default=(0,), help='max:0, mean:1,var:2,min:3')
    parser.add_argument('--c_path', nargs='+',
                        default=None, type=str,
                        help='directory to confounders') #'./datasets_deconf/STAS/train_bag_cls_agnostic_feats_proto_2.npy'
    parser.add_argument('--weight_path', type=str, default=None, help='directory for loading pretrained model')
    parser.add_argument('--distill', type=str, default='MaxMinS', help='')
    parser.add_argument("--graph_dir", default=r"Z:\liver_ai\graph_multi_view", type=str, help="多视图 h5 图文件目录")
    parser.add_argument("--feature_view", default="gigapath", choices=["gigapath", "conch", "concat"],
                        help="IBMIL 输入使用哪个视图")
    parser.add_argument("--max_patches", default=200000, type=int,
                        help="每张 WSI 最多使用多少个 patch token；<=0 表示不采样")

    args = parser.parse_args()

    assert args.model == 'DTFD'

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


    # bags_csv = os.path.join('datasets', args.dataset, args.dataset+'_off.csv') #offical train test
    bags_csv = os.path.join('datasets_csv', args.dataset + '_with_labels_5fold.csv')
    bags_path = pd.read_csv(bags_csv)
    loss_weight = torch.tensor([[1]]).cuda()

    # 遍历每个折数进行训练
    for fold in range(5):
        with open(log_path, 'a+') as log_txt:
            info = '\n' + 'Fold at: ' + str(fold) + '\n'
            log_txt.write(info)
        print('Fold at: ' + str(fold))
        train_path = (bags_path[bags_path['Fold'] != fold]).drop(columns=['Fold'])
        test_path = (bags_path[bags_path['Fold'] == fold]).drop(columns=['Fold'])
    # from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
    #
    # skf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)# StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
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
        train_loader = DataLoader(trainset, 1, shuffle=True, num_workers=0)
        testset = BagDataset(test_path, args)
        test_loader = DataLoader(testset, 1, shuffle=False, num_workers=0)

        '''
            model 
            1. set require_grad    
            2. choose model and set the trainable params 
            3. load init
            '''
        if args.seed is not None:
            random.seed(args.seed)
            torch.manual_seed(args.seed)
            cudnn.deterministic = True

        if args.model == 'DTFD':
            from Models.DTFD.network import DimReduction
            from Models.DTFD.Attention import Attention_Gated as Attention
            from Models.DTFD.Attention import Attention_with_Classifier, Classifier_1fc

            mDim = args.feats_size // 2

            DTFDclassifier = Classifier_1fc(mDim, args.num_classes, 0.0).cuda()
            DTFDattention = Attention(mDim).cuda()
            DTFDdimReduction = DimReduction(args.feats_size, mDim, numLayer_Res=0).cuda()
            DTFDattCls = Attention_with_Classifier(args, L=mDim, num_cls=args.num_classes, \
                                                   droprate=0.0, confounder_path=args.c_path).cuda()

            if args.weight_path:
                state_dict_weights = torch.load(args.weight_path)
                msg = DTFDdimReduction.load_state_dict(state_dict_weights['dim_reduction'], strict=False)
                DTFDdimReduction.eval()
            milnet = [DTFDclassifier, DTFDattention, DTFDdimReduction, DTFDattCls]

        if not isinstance(milnet, list):
            milnet = []
        for sub_net in milnet:
            for name, _ in sub_net.named_parameters():
                print('Training {}'.format(name))
                with open(log_path, 'a+') as log_txt:
                    log_txt.write('\n Training {}'.format(name))

        # loss, optim, schduler for DTFD
        if args.num_classes ==2:
            criterion = nn.BCEWithLogitsLoss()
        else:
            criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        trainable_parameters = []
        trainable_parameters += list(DTFDclassifier.parameters())
        trainable_parameters += list(DTFDattention.parameters())
        if args.weight_path:
            optimizer_adam0 = torch.optim.Adam(trainable_parameters, lr=1e-4, weight_decay=args.weight_decay)
            scheduler0 = torch.optim.lr_scheduler.MultiStepLR(optimizer_adam0, [int(args.num_epochs / 2)], gamma=0.2)
        else:
            trainable_parameters += list(DTFDdimReduction.parameters())
            optimizer_adam0 = torch.optim.Adam(trainable_parameters, lr=1e-4, weight_decay=args.weight_decay)
            scheduler0 = torch.optim.lr_scheduler.MultiStepLR(optimizer_adam0, [int(args.num_epochs / 2)], gamma=0.2)
        optimizer_adam1 = torch.optim.Adam(DTFDattCls.parameters(), lr=1e-4, weight_decay=args.weight_decay)
        scheduler1 = torch.optim.lr_scheduler.MultiStepLR(optimizer_adam1, [int(args.num_epochs / 2)], gamma=0.2)

        best_score = 0

        
        for epoch in range(1, args.num_epochs):
            start_time = time.time()
            # train_loss_bag = train(train_loader, milnet, criterion, optimizer, args, log_path) # iterate all bags
            train_loss_bag = trainDTFD(args, train_loader, DTFDclassifier, \
                                       DTFDdimReduction, DTFDattention, DTFDattCls, optimizer_adam0, optimizer_adam1, epoch,
                                       criterion, \
                                       log_path=log_path)
            print('epoch time:{}'.format(time.time() - start_time))
            # test_loss_bag, avg_score, aucs, thresholds_optimal = test(test_loader, milnet, criterion, optimizer, args, log_path, epoch)
            test_loss_bag, avg_score, aucs, thresholds_optimal = \
                testDTFD(args, test_loader, DTFDclassifier, DTFDdimReduction, DTFDattention, \
                         DTFDattCls, criterion, log_path, epoch)

            info = 'Epoch [%d/%d] train loss: %.4f test loss: %.4f, average score: %.4f, AUC: ' % (
            epoch, args.num_epochs, train_loss_bag, test_loss_bag, avg_score) + '|'.join(
                'class-{}>>{}'.format(*k) for k in enumerate(aucs)) + '\n'
            with open(log_path, 'a+') as log_txt:
                log_txt.write(info)
            print('\r Epoch [%d/%d] train loss: %.4f test loss: %.4f, average score: %.4f, AUC: ' %
                  (epoch, args.num_epochs, train_loss_bag, test_loss_bag, avg_score) + '|'.join(
                'class-{}>>{}'.format(*k) for k in enumerate(aucs)))
            if scheduler0:
                scheduler0.step()
            scheduler1.step()
            current_score = (sum(aucs) + avg_score) / 2
            if current_score >= best_score:
                best_score = current_score
                save_name = os.path.join(save_path, str(run + 1) + f'_{fold}.pth')
                tsave_dict = {
                    'classifier': DTFDclassifier.state_dict(),
                    'dim_reduction': DTFDdimReduction.state_dict(),
                    'attention': DTFDattention.state_dict(),
                    'att_classifier': DTFDattCls.state_dict()
                }
                torch.save(tsave_dict, save_name)
                # torch.save(milnet.state_dict(), save_name)
                # if args.dataset=='TCGA-lung':
                #     print('Best model saved at: ' + save_name + ' Best thresholds: LUAD %.4f, LUSC %.4f' % (thresholds_optimal[0], thresholds_optimal[1]))
                # else:
                with open(log_path, 'a+') as log_txt:
                    info = 'Best model saved at: ' + save_name + '\n'
                    log_txt.write(info)
                    info = 'Best thresholds ===>>> ' + '|'.join(
                        'class-{}>>{}'.format(*k) for k in enumerate(thresholds_optimal)) + '\n'
                    log_txt.write(info)
                print('Best model saved at: ' + save_name)
                print(
                    'Best thresholds ===>>> ' + '|'.join('class-{}>>{}'.format(*k) for k in enumerate(thresholds_optimal)))
        log_txt.close()


if __name__ == '__main__':
    main()