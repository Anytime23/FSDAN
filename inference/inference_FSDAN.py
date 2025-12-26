import argparse
import time
import cv2
import glob
import numpy as np
import os
import torch
from collections import OrderedDict
from basicsr.archs.FSDAN_arch import FSDAN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='')
    parser.add_argument('--output', type=str, default='', help='output folder')
    args = parser.parse_args()

    # 三个测试数据集路径
    test_datasets = {
        "BSD100": "/root/autodl-tmp/text_datasets/BSD100/mod4/LRx4",
        "Urban100": "/root/autodl-tmp/text_datasets/Urban100/mod4/LRx4",
        "Manga109": "/root/autodl-tmp/text_datasets/Manga109/mod4/LRx4"
    }

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # set up model
    model = FSDAN(channels=48, num_DFEB=6, upscale_factor=4)
    model.load_state_dict(torch.load(args.model_path)['params'], strict=True)
    model.eval()
    model = model.to(device)

    for dataset_name, dataset_path in test_datasets.items():
        print(f'\n========== Testing on {dataset_name} ==========')
        test_results = OrderedDict()
        test_results['runtime'] = []

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        output_dir = os.path.join(args.output, dataset_name)
        os.makedirs(output_dir, exist_ok=True)

        for idx, path in enumerate(sorted(glob.glob(os.path.join(dataset_path, '*')))):
            imgname = os.path.splitext(os.path.basename(path))[0]
            print('Testing', idx, imgname)
            # read image
            img = cv2.imread(path, cv2.IMREAD_COLOR).astype(np.float32) / 255.
            img = torch.from_numpy(np.transpose(img[:, :, [2, 1, 0]], (2, 0, 1))).float()
            img = img.unsqueeze(0).to(device)

            # inference
            try:
                with torch.no_grad():
                    start.record()
                    output = model(img)
                    end.record()
                    torch.cuda.synchronize()
                    test_results['runtime'].append(start.elapsed_time(end))  # milliseconds
            except Exception as error:
                print('Error', error, imgname)
            else:
                # save image
                output = output.data.squeeze().float().cpu().clamp_(0, 1).numpy()
                output = np.transpose(output[[2, 1, 0], :, :], (1, 2, 0))
                output = (output * 255.0).round().astype(np.uint8)
                cv2.imwrite(os.path.join(output_dir, f'{imgname}.png'), output)

        tot_runtime = sum(test_results['runtime']) / 1000.0
        ave_runtime = sum(test_results['runtime']) / len(test_results['runtime']) / 1000.0
        print('------> Total runtime of ({}) is : {:.6f} seconds = {:.2f} ms'.format(dataset_name, tot_runtime, tot_runtime * 1000))
        print('------> Average runtime of ({}) is : {:.6f} seconds = {:.2f} ms'.format(dataset_name, ave_runtime, ave_runtime * 1000))


if __name__ == '__main__':
    main()
