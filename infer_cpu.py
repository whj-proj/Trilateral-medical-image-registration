import glob
import os, losses, utils

import cv2
from torch.utils.data import DataLoader
from data import datasets, trans
import numpy as np
import torch
from torchvision import transforms

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import axes3d
from natsort import natsorted
from models_crossfusion_v7 import RDP
import random
import torch.nn.functional as F
import torch.nn as nn
from flow2rgb import *

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def plot_grid(ax, gridx, gridy, **kwargs):
    for i in range(gridx.shape[0]):
        ax.plot(gridx[i, :], gridy[i, :], **kwargs)
    for i in range(gridx.shape[1]):
        ax.plot(gridx[:, i], gridy[:, i], **kwargs)


def grid2contour(grid, img_x, img_y, img_z, idx=85, dim=0, grid_size=(3,2)):######## idx=80
    '''
    grid--image_grid used to show deform field
    type: numpy ndarray, shape： (h, w, 2), value range：(-1, 1)
    '''

    shape = grid.shape[2:]

    # need to normalize grid values to [-1, 1] for resampler
    for i in range(len(shape)):
        grid[:, i, ...] = 2 * (grid[:, i, ...] / (shape[i] - 1) - 0.5)

    grid = grid.squeeze(0).detach().cpu().numpy()
    grid = grid.transpose((1, 2, 3, 0)) # D, H, W, 3


    if dim == 0:
        grid = grid[idx, :, :, : 2]

    elif dim == 1:
        grid = grid[:, idx, :, 1:]
        # pseudocolor = flow2rgb(grid*5)
    elif dim == 2:
        grid = grid[:, :, idx, [0,2]]

    assert grid.ndim == 3
    # x = np.arange(-1, 1, 2 / grid.shape[1])
    # y = np.arange(-1, 1, 2 / grid.shape[0])
    # X, Y = np.meshgrid(x, y)
    # Z1 = grid[:, :, 0] + 2  # remove the dashed line
    # Z1 = Z1[::-1]  # vertical flip
    # Z2 = grid[:, :, 1] + 2


    x = np.arange(-1, 1, 2 / (grid.shape[1] / grid_size[1]))
    y = np.arange(-1, 1, 2 / (grid.shape[0] / grid_size[0]))
    X, Y = np.meshgrid(x, y)

    # X,Y = np.meshgrid(np.linspace(-1,1,72),np.linspace(-1,1,72)) #生产网格大小

    # distx = X  # 间隔取变形场
    # disty = Y

    distx = X + grid[::grid_size[0], ::grid_size[1], 0]
    disty = Y + grid[::grid_size[0], ::grid_size[1], 1]

    # distx = np.clip(distx, -1, 1)
    # disty = np.clip(disty, -1, 1)

    fig, ax = plt.subplots()
    plot_grid(ax, distx, disty, color="C0")
    plt.xticks([])  # 去掉横坐标值
    plt.yticks([])  # 去掉纵坐标值
    plt.show()

    img_x = img_x.squeeze(0).permute(1, 2, 3, 0).cpu().detach().numpy()
    img_y = img_y.squeeze(0).permute(1, 2, 3, 0).cpu().detach().numpy()
    img_z = img_z.squeeze(0).permute(1, 2, 3, 0).cpu().detach().numpy()
    if dim == 0:
        cv2.imshow('x', np.uint8(img_x[idx, :, :, :] * 255))
        cv2.imshow('y', np.uint8(img_y[idx, :, :, :] * 255))
        cv2.imshow('z', np.uint8(img_z[idx, :, :, :] * 255))
        # cv2.imwrite('z.png',np.uint8(img_z[idx, :, :, :] * 255))

    elif dim == 1:
        cv2.imshow('x', np.uint8(img_x[:, idx, :, :] * 255))
        cv2.imshow('y', np.uint8(img_y[:, idx, :, :] * 255))
        cv2.imshow('z', np.uint8(img_z[:, idx, :, :] * 255))
    elif dim == 2:
        cv2.imshow('x', np.uint8(img_x[:, :, idx, :] * 255))
        cv2.imshow('y', np.uint8(img_y[:, :, idx, :] * 255))
        cv2.imshow('z', np.uint8(img_z[:, :, idx, :] * 255))

    pseudocolor = flow2rgb((grid+1)/2)
    cv2.imshow('pseudocolor', pseudocolor)
    # cv2.imwrite('pseudocolor.png', pseudocolor*255)

    k = cv2.waitKey(0)
    if k == ord('q'):
        cv2.destroyAllWindows()



def same_seeds(seed):
    # Python built-in random module
    random.seed(seed)
    # Numpy
    np.random.seed(seed)
    # Torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True

same_seeds(24)

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.vals = []
        self.std = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        self.vals.append(val)
        self.std = np.std(self.vals)

def main():

    # val_dir = 'D:/Dataset_list/LPBA/Val/' ### 'D:/Dataset_list/LPBA/Val/'  for LBPA dataset

    weights = [1, 1]  # loss weights
    lr = 0.0001
    model_idx = -1
    model_folder = 'RDP_ncc_{}_reg_{}_lr_{}_54r/'.format(weights[0], weights[1], lr)
    model_dir = 'experiments/' + model_folder
    dataset_name = 'LPBA'

    if dataset_name == 'LPBA':
        val_dir = 'D:/Dataset_list/LPBA/Val/'
        seg_norm = trans.Seg_norm()
        dice_val_VOI = utils.dice_val_VOI
        img_size = (160, 192, 160)  ##### for IXI dataset
        dataset_val = datasets.LPBABrainInferDatasetS2S

    elif dataset_name == 'IXI':
        val_dir = 'D:/Dataset_list/IXI_data/Val/'
        alt_dir = 'D:/Dataset_list/IXI_data/atlas.pkl'
        seg_norm = trans.Seg_norm_IXI()
        dice_val_VOI = utils.dice_val_VOI_IXI
        img_size = (160, 192, 224)  ##### for IXI dataset
        dataset_val = datasets.IXIBrainInferDataset


    model = RDP(img_size, channels=16)
    best_model = torch.load(model_dir + natsorted(os.listdir(model_dir))[model_idx], map_location=device)['state_dict']
    print('Best model: {}'.format(natsorted(os.listdir(model_dir))[model_idx]))

    ###############################customer datapath ###############################################
    # best_model = torch.load('IXI.pth.tar',map_location=device)['state_dict']  ####################################
    # model = nn.DataParallel(model, device_ids=list(range(torch.cuda.device_count()))) #############
    ##################################################################################################

    model.load_state_dict(best_model)
    model.to(device)
    reg_model = utils.register_model(img_size, 'nearest')
    reg_model = nn.DataParallel(reg_model, device_ids=list(range(torch.cuda.device_count())))  #############
    reg_model.to(device)

    test_composed = transforms.Compose([seg_norm,
                                        # trans.Resize_img(img_size), ##############################
                                        trans.NumpyType((np.float32, np.int16)),
                                        ])
    if dataset_name == 'LPBA':
        test_set = dataset_val(glob.glob(val_dir + '*.pkl'), transforms=test_composed)
    elif dataset_name == 'IXI':
        test_set = dataset_val(glob.glob(val_dir + '*.pkl'), atlas_path=alt_dir, transforms=test_composed)

    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0, pin_memory=True, drop_last=True)
    eval_dsc_def = AverageMeter()
    eval_dsc_raw = AverageMeter()
    eval_det = AverageMeter()


    with torch.no_grad():
        stdy_idx = 0
        for data in test_loader:
            model.eval()
            data = [t.cuda() if torch.cuda.is_available() else t.cpu() for t in data]
            x = data[0]
            y = data[1]
            x_seg = data[2]
            y_seg = data[3]

            ######################### Interpolate for IXI dataset #############################
            # x = F.interpolate(x, size=img_size, mode='nearest')
            # y = F.interpolate(y, size=img_size, mode='nearest')
            # x_seg = F.interpolate(x_seg.float(), size=img_size, mode='nearest')
            # y_seg = F.interpolate(y_seg.float(), size=img_size, mode='nearest')
            # x = F.avg_pool3d(x,(2, 2, 2), stride=(2, 2, 2))
            # y = F.avg_pool3d(y, (2, 2, 2), stride=(2, 2, 2))
            # x_seg = F.avg_pool3d(x_seg.float(), (2, 2, 2), stride=(2, 2, 2))
            # y_seg = F.avg_pool3d(y_seg.float(), (2, 2, 2), stride=(2, 2, 2))
            ###################################################################################

            x_def, flow, warp_flow = model(x,y)
            def_out = reg_model([x_seg.cuda().float(), flow.cuda()]) if torch.cuda.is_available() else reg_model([x_seg.cpu().float(), flow.cpu()])

            # visual = reg_model([x.cuda().float(), warp_flow[6].cuda()]) if torch.cuda.is_available() else reg_model(
            #     [x.cpu().float(), warp_flow[6].cpu()])
            # grid2contour(warp_flow[6], x, y, visual) ############################################################

            grid2contour(flow, x, y, x_def)

            tar = y.detach().cpu().numpy()[0, 0, :, :, :]
            jac_det = utils.jacobian_determinant_vxm(flow.detach().cpu().numpy()[0, :, :, :, :])
            eval_det.update(np.sum(jac_det <= 0) / np.prod(tar.shape), x.size(0))
            dsc_trans = dice_val_VOI(def_out.long(), y_seg.long()) ####################################
            dsc_raw = dice_val_VOI(x_seg.long(), y_seg.long())     ####################################
            print('Trans dsc: {:.4f}, Raw dsc: {:.4f}'.format(dsc_trans.item(),dsc_raw.item()))
            eval_dsc_def.update(dsc_trans.item(), x.size(0))
            eval_dsc_raw.update(dsc_raw.item(), x.size(0))
            stdy_idx += 1
        print('Deformed DSC: {:.3f} +- {:.3f}, Affine DSC: {:.3f} +- {:.3f}'.format(eval_dsc_def.avg,
                                                                                    eval_dsc_def.std,
                                                                                    eval_dsc_raw.avg,
                                                                                    eval_dsc_raw.std))
        print('deformed det: {}, std: {}'.format(eval_det.avg, eval_det.std))


if __name__ == '__main__':
    '''
    GPU configuration
    '''
    GPU_iden = 0
    GPU_num = torch.cuda.device_count()
    print('Number of GPU: ' + str(GPU_num))
    for GPU_idx in range(GPU_num):
        GPU_name = torch.cuda.get_device_name(GPU_idx)
        print('     GPU #' + str(GPU_idx) + ': ' + GPU_name)
    # torch.cuda.set_device(GPU_iden)
    GPU_avai = torch.cuda.is_available()
    # print('Currently using: ' + torch.cuda.get_device_name(GPU_iden))
    print('If the GPU is available? ' + str(GPU_avai))
    main()