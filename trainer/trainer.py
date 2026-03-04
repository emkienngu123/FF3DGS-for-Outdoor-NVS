import time
from collections import defaultdict
from tqdm import tqdm

import torch
import torch.distributed as dist
from torch import Tensor

from utils import Logger

from lpips import LPIPS
from jaxtyping import Float, UInt8
from skimage.metrics import structural_similarity
from einops import reduce

from PIL import Image
from pathlib import Path
from einops import rearrange, repeat
from typing import Union
import numpy as np
import matplotlib.pyplot as plt
import pytransform3d.camera as pc
import pytransform3d.transformations as pt
import pytransform3d.transformations as pt
from tqdm import tqdm
import cv2
from nuscenes.utils.geometry_utils import view_points, box_in_image, BoxVisibility
from nuscenes.utils.data_classes import Box

FloatImage = Union[
    Float[Tensor, "height width"],
    Float[Tensor, "channel height width"],
    Float[Tensor, "batch channel height width"],
]

def save_images_from_inputs_and_outputs(inputs, outputs, render_cam=0, save_path="debug_image.png"):
    img_input = outputs[('cam', render_cam)][('gaussian_color', 1, 0)][0].detach().cpu().permute(1,2,0).numpy()
    img_input = np.clip(img_input, 0, 1)
    
    # Save the input image
    input_save_path = Path(save_path)
    # Ensure parent directory exists
    input_save_path.parent.mkdir(parents=True, exist_ok=True)
    
    Image.fromarray((img_input * 255).astype(np.uint8)).save(input_save_path)
    print(f"Saved image to {input_save_path}")

def save_6cam_comparison_grid(inputs, outputs, save_path="results/vis/comparison.png", frame_id=1):
    """
    Save a comparison grid with 6 cameras:
    - Row 1: Rendered images (gaussian_color)
    - Row 2: Ground truth images
    """
    num_cameras = 6
    
    rendered_images = []
    gt_images = []
    
    for cam in range(num_cameras):
        # Get rendered image
        rendered = outputs[('cam', cam)][('gaussian_color', frame_id, 0)][0].detach().cpu().permute(1, 2, 0).numpy()
        rendered = np.clip(rendered, 0, 1)
        rendered_images.append(rendered)
        
        # Get ground truth image
        gt = inputs[('color', frame_id, 0)][0, cam].detach().cpu().permute(1, 2, 0).numpy()
        gt = np.clip(gt, 0, 1)
        gt_images.append(gt)
    
    # Concatenate row 1 (rendered) and row 2 (GT)
    row1 = np.concatenate(rendered_images, axis=1)  # 6 cameras horizontally
    row2 = np.concatenate(gt_images, axis=1)        # 6 cameras horizontally
    grid = np.concatenate([row1, row2], axis=0)     # Stack rows vertically
    
    # Save the grid
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((grid * 255).astype(np.uint8)).save(save_path)
    print(f"Saved 6-camera comparison grid to {save_path}")
    
def plot_rgb_and_gaussians_with_one_camera(inputs, outputs, metrics = None , save_path: Union[str, Path] = None , render_cam = 5):
    num_cameras = 6
    batch_idx = 0
    render_cam = 1
    image_width = 228
    image_height = 114

    # --- 2. PLOT THE SCENE ---
    fig = plt.figure(figsize=(22, 8))

    # --- (A) Input Image subplot ---
    ax_img0 = fig.add_subplot(1, 4, 1)
    img_input = inputs[('color_aug', 0, 0)][0, render_cam].detach().cpu().permute(1,2,0).numpy()
    
    img_input = np.clip(img_input, 0, 1)
    ax_img0.imshow(img_input)
    ax_img0.set_title("Input Image (color_aug, t=0)")
    ax_img0.axis('off')

    # --- (A) Input Image subplot ---
    ax_img1 = fig.add_subplot(1, 4, 2)
    img_input = inputs[('color_aug', 1, 0)][0, render_cam].detach().cpu().permute(1,2,0).numpy()
    img_input = np.clip(img_input, 0, 1)
    ax_img1.imshow(img_input)
    ax_img1.set_title("Input Image (color_aug, t=1)")
    ax_img1.axis('off')

    # --- (B) Gaussian Render subplot ---
    ax_img2 = fig.add_subplot(1, 4, 3)
    img_gauss = outputs[('cam', render_cam)][('gaussian_color', 1, 0)][0].detach().cpu().permute(1,2,0).numpy()
    img_gauss = np.clip(img_gauss, 0, 1)
    ax_img2.imshow(img_gauss)
    ax_img2.set_title("Rendered Gaussian Color (t=1)")
    ax_img2.axis('off')

    # --- (C) 3D Scene subplot ---
    ax = fig.add_subplot(1, 4, 4, projection='3d')
    ax.view_init(elev=20, azim=-90)
    ax.dist = 5

    # Get a colormap to make each camera a different color
    colors = plt.cm.jet(np.linspace(0, 1, num_cameras))

    # Get sensor size (assuming it's the same for all)
    sensor_size_pixels = np.array([image_width, image_height])

    # --- Loop and Plot All 6 Cameras ---
    for cam in range(num_cameras):
        sensor_size_pixels = np.array([114, 228])
        K_4x4 = inputs[('K', 0)][batch_idx, cam]
        K_3x3_np = K_4x4[:3, :3].detach().cpu().numpy()
        cam2world_t0_tensor = outputs[('cam', cam)][('c2e_extr', 0, 0)][batch_idx]
        cam2world_t0_np = cam2world_t0_tensor.detach().cpu().numpy()
        cam2world_t1_tensor = outputs[('cam', cam)][('c2e_extr', 1, 0)][batch_idx]
        cam2world_t1_np = cam2world_t1_tensor.detach().cpu().numpy()
        xyz_t0_tensor = outputs[('cam', cam)][('xyz', 0, 0)][batch_idx]
        valid_mask_tensor = outputs[('cam', cam)][('pts_valid', 0, 0)][batch_idx]
        valid_mask_bool = valid_mask_tensor.bool()
        valid_xyz_tensor = xyz_t0_tensor[valid_mask_bool]
        valid_xyz_np = valid_xyz_tensor.detach().cpu().numpy()

        pc.plot_camera(
            ax,
            M=K_3x3_np,
            cam2world=cam2world_t0_np,
            sensor_size=sensor_size_pixels,
            virtual_image_distance=0.5 if cam != render_cam else 2,
            color='blue' if cam != render_cam else 'cyan',
            label='Cam (t=0)'
        )

        pc.plot_camera(
            ax,
            M=K_3x3_np,
            cam2world=cam2world_t1_np,
            sensor_size=sensor_size_pixels,
            virtual_image_distance=0.5 if cam != render_cam else 2,
            color='red' if cam != render_cam else 'orange',
            label='Cam (t=1)'
        )

        ax.scatter(
            valid_xyz_np[:, 0],
            valid_xyz_np[:, 1],
            valid_xyz_np[:, 2],
            s=1,
            color='green',
            alpha=0.2,
            label='Points (t=0)'
        )

    # --- Add World Origin for reference ---
    pt.plot_transform(ax, A2B=np.eye(4), s=0.5, name="World Origin")

    ax.set_xlim([-5, 5])
    ax.set_ylim([0, 5])
    ax.set_zlim([-5, 5])

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Plot of 6 Cameras')
    ax.set_aspect('auto')

    plt.tight_layout()

    # save or show and then close
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=200, bbox_inches='tight', transparent=True)
        plt.close(fig)
    else:
        plt.show()

def plot_rgb_and_gaussians_with_all_cameras(inputs , outputs , metrics : dict = None , save_path: Union[str, Path] = None):
    num_cameras = 6
    image_width = 228
    image_height = 114

    # --- 2. PLOT THE SCENE ---
    num_cameras = 6
    batch_idx = 0

    # Create figure: wide, not tall
    fig = plt.figure(figsize=(20, 4 * num_cameras))

    # GRID LAYOUT:
    # Left: 3 columns × num_cameras rows   -> camera images
    # Right: 1 big subplot                 -> 3D scene
    #
    # Total columns = 4
    # Columns 1–3: images
    # Column 4:     3D scene

    grid = plt.GridSpec(num_cameras, 4, figure=fig, wspace=0.4, hspace=0.6)

    for cam in range(num_cameras):

        # --- t=0 image ---
        ax0 = fig.add_subplot(grid[cam, 0])
        img = inputs[('color_aug', 0, 0)][0, cam].detach().cpu().permute(1,2,0).numpy()
        ax0.imshow(np.clip(img, 0, 1))
        ax0.set_title(f"Cam {cam} – t=0")
        ax0.axis('off')

        # --- t=1 image ---
        ax1 = fig.add_subplot(grid[cam, 1])
        img = inputs[('color_aug', 1, 0)][0, cam].detach().cpu().permute(1,2,0).numpy()
        ax1.imshow(np.clip(img, 0, 1))
        ax1.set_title(f"Cam {cam} – t=1")
        ax1.axis('off')

        # --- gaussian render ---
        ax2 = fig.add_subplot(grid[cam, 2])
        img = outputs[('cam', cam)][('gaussian_color', 1, 0)][0].detach().cpu().permute(1,2,0).numpy()
        ax2.imshow(np.clip(img, 0, 1))
        ax2.set_title(f"Gauss {cam} – t=1")
        ax2.axis('off')


    # -------------------------
    #    BIG 3D PLOT (right)
    # -------------------------
    ax = fig.add_subplot(grid[:, 3], projection='3d')
    ax.view_init(elev=20, azim=-90)
    ax.dist = 6

    # Get a colormap to make each camera a different color
    colors = plt.cm.jet(np.linspace(0, 1, num_cameras))

    # Get sensor size (assuming it's the same for all)
    sensor_size_pixels = np.array([image_width, image_height])

    # --- Loop and Plot All 6 Cameras ---
    for cam in range(num_cameras):
        
        # --- Extract data for this camera ---
        sensor_size_pixels = np.array([114, 228])
        K_4x4 = inputs[('K', 0)][batch_idx, cam]
        K_3x3_np = K_4x4[:3, :3].detach().cpu().numpy()
        
        # --- Get Camera Pose at t=0 ---
        cam2world_t0_tensor = outputs[('cam', cam)][('c2e_extr', 0, 0)][batch_idx]
        cam2world_t0_np = cam2world_t0_tensor.detach().cpu().numpy()
        
        # --- Get Camera Pose at t=1 ---
        cam2world_t1_tensor = outputs[('cam', cam)][('c2e_extr', 1, 0)][batch_idx]
        cam2world_t1_np = cam2world_t1_tensor.detach().cpu().numpy()
        
        # --- Get Point Cloud at t=0 ---
        xyz_t0_tensor = outputs[('cam', cam)][('xyz', 0, 0)][batch_idx]
        valid_mask_tensor = outputs[('cam', cam)][('pts_valid', 0, 0)][batch_idx]
        
        # Filter points using the valid mask
        valid_mask_bool = valid_mask_tensor.bool()
        valid_xyz_tensor = xyz_t0_tensor[valid_mask_bool]
        
        # Convert to NumPy for plotting
        valid_xyz_np = valid_xyz_tensor.detach().cpu().numpy()


        pc.plot_camera(
            ax,
            M=K_3x3_np,
            cam2world=cam2world_t0_np,
            sensor_size=sensor_size_pixels,
            virtual_image_distance=0.5, # How long to draw the frustum
            color='blue',
            label='Cam (t=0)'
        )
        
        # --- Plot Camera at t=1 (Red) ---
        pc.plot_camera(
            ax,
            M=K_3x3_np,
            cam2world=cam2world_t1_np,
            sensor_size=sensor_size_pixels,
            virtual_image_distance=0.5,
            color='red',
            label='Cam (t=1)'
        )
        
        # --- Plot the Point Cloud (Green) ---
        # Note: Plotting 25k points can be slow. 
        # 's=1' makes the points small, 'alpha=0.2' makes them transparent.
        ax.scatter(
            valid_xyz_np[:, 0], 
            valid_xyz_np[:, 1], 
            valid_xyz_np[:, 2], 
            s=1,                  # Make points small
            color='green',
            alpha=0.2,            # Add transparency
            label='Points (t=0)'
        )


        

    # --- Add World Origin for reference ---
    pt.plot_transform(ax, A2B=np.eye(4), s=0.5, name="World Origin")

    ax.set_xlim([-5, 5])
    ax.set_ylim([0, 5])
    ax.set_zlim([-5, 10])


    # --- Set plot labels and aspect ratio ---
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Plot of 6 Cameras')
    ax.set_aspect('auto')

    if metrics is not None:
        txt = f"PSNR: {metrics.get('psnr', 0):.3f}   SSIM: {metrics.get('ssim', 0):.3f}   LPIPS: {metrics.get('lpips', 0):.4f}"
        fig.suptitle(txt, fontsize=12)


    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # save or show and then close
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=200, bbox_inches='tight', transparent=True)
        plt.close(fig)
    else:
        plt.show()


def plot_camera(inputs , outputs , metrics : dict = None , save_path: Union[str, Path] = None , render_cam = 5):
    num_cameras = 6
    batch_idx = 0
    image_width = 228
    image_height = 114

    # --- 2. PLOT THE SCENE ---
    fig = plt.figure(figsize=(10, 10))

    # --- (C) 3D Scene subplot ---
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    ax.view_init(elev=20, azim=-90)
    ax.dist = 5

    # Get a colormap to make each camera a different color
    colors = plt.cm.jet(np.linspace(0, 1, num_cameras))

    # Get sensor size (assuming it's the same for all)
    sensor_size_pixels = np.array([image_width, image_height])

    # --- Loop and Plot All 6 Cameras ---
    for cam in range(num_cameras):

        sensor_size_pixels = np.array([114, 228])
        K_4x4 = inputs[('K', 0)][batch_idx, cam]
        K_3x3_np = K_4x4[:3, :3].detach().cpu().numpy()
        cam2world_t0_tensor = outputs[('cam', cam)][('c2e_extr', 0, 0)][batch_idx]
        cam2world_t0_np = cam2world_t0_tensor.detach().cpu().numpy()
        cam2world_t1_tensor = outputs[('cam', cam)][('c2e_extr', 1, 0)][batch_idx]
        cam2world_t1_np = cam2world_t1_tensor.detach().cpu().numpy()
        
        xyz_t0_tensor = outputs[('cam', cam)][('xyz', 0, 0)][batch_idx]
        valid_mask_tensor = outputs[('cam', cam)][('pts_valid', 0, 0)][batch_idx]
        valid_mask_bool = valid_mask_tensor.bool()
        valid_xyz_tensor = xyz_t0_tensor[valid_mask_bool]
        valid_xyz_np = valid_xyz_tensor.detach().cpu().numpy()


        if True:
            pc.plot_camera(
                ax,
                M=K_3x3_np,
                cam2world=cam2world_t0_np,
                sensor_size=sensor_size_pixels,
                virtual_image_distance=0.5,
                color='blue',
                label='Cam (t=0)'
            )

            pc.plot_camera(
                ax,
                M=K_3x3_np,
                cam2world=cam2world_t1_np,
                sensor_size=sensor_size_pixels,
                virtual_image_distance=0.5,
                color='red',
                label='Cam (t=1)'
            )

        ax.scatter(
            valid_xyz_np[:, 0],
            valid_xyz_np[:, 1],
            valid_xyz_np[:, 2],
            s=1,
            color='green',
            alpha=0.2,
            label='Points (t=0)'
        )

    # --- Add World Origin for reference ---
    #pt.plot_transform(ax, A2B=np.eye(4), s=0.5, name="World Origin")

    ax.set_xlim([-5, 5])
    ax.set_ylim([0, 5])
    ax.set_zlim([-5, 5])

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    #ax.set_title('Plot of 6 Cameras')
    ax.set_aspect('auto')

    plt.tight_layout()

    # save or show and then close
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=200, bbox_inches='tight', transparent=True)
        plt.close(fig)
    else:
        plt.show()
    


class DrivingForwardTrainer:
    """
    Trainer class for training and evaluation
    """
    def __init__(self, cfg, rank, use_tb=True):
        self.read_config(cfg)
        self.rank = rank        
        if rank == 0:
            self.logger = Logger(cfg, use_tb)
            self.depth_metric_names = self.logger.get_metric_names()

        self.lpips = LPIPS(net="vgg").cuda(rank)

    def read_config(self, cfg):
        for attr in cfg.keys(): 
            for k, v in cfg[attr].items():
                setattr(self, k, v)

    def learn(self, model):
        """
        This function sets training process.
        """        
        train_dataloader = model.train_dataloader()
        if self.rank == 0:
            val_dataloader = model.val_dataloader()
            self.val_iter = iter(val_dataloader)
        
        self.step = 0
        start_time = time.time()
        for self.epoch in range(self.num_epochs):
                
            self.train(model, train_dataloader, start_time)
            
            # save model after each epoch using rank 0 gpu 
            if self.rank == 0:
                model.save_model(self.epoch)
                print('-'*110) 
                
            if self.ddp_enable:
                dist.barrier()
                
        if self.rank == 0:
            self.logger.close_tb()
        
    def train(self, model, data_loader, start_time):
        """
        This function trains models.
        """
        model.set_train()
        pbar = tqdm(total=len(data_loader), desc='training on epoch {}'.format(self.epoch), mininterval=100)
        for batch_idx, inputs in enumerate(data_loader):         
            before_op_time = time.time()
            model.optimizer.zero_grad(set_to_none=True)
            outputs, losses = model.process_batch(inputs, self.rank)
            losses['total_loss'].backward()
            model.optimizer.step()

            if self.rank == 0: 
                self.logger.update(
                    'train', 
                    self.epoch, 
                    self.world_size,
                    batch_idx, 
                    self.step,
                    start_time,
                    before_op_time, 
                    inputs,
                    outputs,
                    losses
                )

                if self.logger.is_checkpoint(self.step):
                    self.validate(model)

            self.step += 1
            pbar.update(1)

        pbar.close()
        model.lr_scheduler.step()
        
    @torch.no_grad()
    def validate(self, model, vis_results=False):
        """
        This function validates models on the validation dataset to monitor training process.
        """
        val_dataloader = model.val_dataloader()
        val_iter = iter(val_dataloader)
        
        # Ensure the model is in validation mode
        model.set_val()
        
        # Access NuScenes object for visualization
        if hasattr(val_dataloader.dataset, 'dataset'):
             self.nusc = val_dataloader.dataset.dataset


        avg_reconstruction_metric = defaultdict(float)

        inputs = next(val_iter)
        outputs, _ = model.process_batch(inputs, self.rank)
            
        psnr, ssim, lpips= self.compute_reconstruction_metrics(inputs, outputs)

        avg_reconstruction_metric['psnr'] += psnr   
        avg_reconstruction_metric['ssim'] += ssim
        avg_reconstruction_metric['lpips'] += lpips

        print('Validation reconstruction result...\n')
        print(f"\n{inputs['token'][0]}")
        self.logger.print_perf(avg_reconstruction_metric, 'reconstruction')

        # Set the model back to training mode
        model.set_train()

    @torch.no_grad()
    def evaluate(self, model):
        """
        This function evaluates models on validation dataset of samples with context.
        """
        eval_dataloader = model.eval_dataloader()

        # load model
        model.load_weights()
        model.load_weights()
        model.set_eval()
        
        # Access NuScenes object for visualization
        if hasattr(eval_dataloader.dataset, 'dataset'):
             self.nusc = eval_dataloader.dataset.dataset


        avg_reconstruction_metric = defaultdict(float)

        count = 0

        process = tqdm(eval_dataloader)
        for batch_idx, inputs in enumerate(process):
            outputs, _ = model.process_batch(inputs, self.rank)

            
            
            psnr, ssim, lpips= self.compute_reconstruction_metrics(inputs, outputs)
            batch_reconstruction_metric = {'psnr' : psnr , 'ssim' : ssim , 'lpips' : lpips}

            avg_reconstruction_metric['psnr'] += psnr   
            avg_reconstruction_metric['ssim'] += ssim
            avg_reconstruction_metric['lpips'] += lpips
            count += 1
            #plot_rgb_and_gaussians_with_all_cameras(inputs=inputs , outputs=outputs , metrics=batch_reconstruction_metric , save_path=f"results/vis2/{batch_idx}_{inputs['token'][0]}_NVS")
            #plot_camera(inputs=inputs , outputs=outputs , metrics=batch_reconstruction_metric , save_path=f"results/vis/{batch_idx}_cams.png" , render_cam = 1)
            #save_images_from_inputs_and_outputs(inputs=inputs , outputs=outputs , render_cam = 1 , save_path=f"results/vis/{batch_idx}_input.png")
            # Save camera 1 rendered and GT images
            frame_id = 1 if self.novel_view_mode == 'SF' else 0
            cam = 1
            rendered_img = outputs[('cam', cam)][('gaussian_color', frame_id, 0)]
            gt_img = inputs[('color', frame_id, 0)][:, cam, ...]
            self.save_image(rendered_img, Path("results/vis") / f"{batch_idx}_{inputs['token'][0]}_cam1_rendered.png")
            self.save_image(gt_img, Path("results/vis") / f"{batch_idx}_{inputs['token'][0]}_cam1_gt.png")
            process.set_description(f"PSNR: {psnr:.4f}, SSIM: {ssim:.4f}, LPIPS: {lpips:.4f}")

            print(f"\n{inputs['token'][0]}")
            print(f"avg PSNR: {avg_reconstruction_metric['psnr']/count:.4f}, avg SSIM: {avg_reconstruction_metric['ssim']/count:.4f}, avg LPIPS: {avg_reconstruction_metric['lpips']/count:.4f}")
            

            
        avg_reconstruction_metric['psnr'] /= len(eval_dataloader)
        avg_reconstruction_metric['ssim'] /= len(eval_dataloader)
        avg_reconstruction_metric['lpips'] /= len(eval_dataloader)

        print('Evaluation reconstruction result...\n')
        self.logger.print_perf(avg_reconstruction_metric, 'reconstruction')

    def save_image(
        self,
        image: FloatImage,
        path: Union[Path, str],
        token: str = None,
        cam_idx: int = None,
        intrinsic: np.ndarray = None
    ) -> None:
        """Save an image. Assumed to be in range 0-1."""

        # Create the parent directory if it doesn't already exist.
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)

        img_uint8 = self.prep_image(image)
        
        # Draw bounding boxes if token and cam_idx provided
        if token is not None and cam_idx is not None:
             # Map cam_idx to Name
             # Order: ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT', 'CAM_BACK']
             cam_names = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT', 'CAM_BACK']
             if 0 <= cam_idx < len(cam_names):
                 cam_name = cam_names[cam_idx]
                 img_uint8 = self.draw_bounding_boxes(img_uint8.copy(), token, cam_name, intrinsic)

        # Save the image.
        Image.fromarray(img_uint8).save(path)

    def save_mask(
        self,
        image: FloatImage,
        path: Union[Path, str],
    ) -> None:
        """Save a mask image. White pixels -> White, Others -> Black."""
        # Create the parent directory if it doesn't already exist.
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)

        img_uint8 = self.prep_image(image)
        
        # Create mask: White (255, 255, 255) remains White, others become Black
        # Check if all channels are 255
        is_white = np.all(img_uint8 >= 230, axis=-1)
        
        mask_img = np.ones_like(img_uint8)
        mask_img[is_white] = 0
        
        Image.fromarray(mask_img).save(path)



    def draw_bounding_boxes(self, img_uint8, token, cam_name, intrinsic=None):
        """
        Draw bounding boxes on the image using NuScenes SDK.
        img_uint8: (H, W, 3) image
        token: sample token
        cam_name: camera name (e.g. CAM_FRONT)
        intrinsic: (3, 3) numpy array - camera intrinsics. If None, use nusc provided ones.
        """
        if not hasattr(self, 'nusc'):
            return img_uint8
            
        nusc = self.nusc
        try:
            sample = nusc.get('sample', token)
            sd_token = sample['data'][cam_name]
            _, boxes, original_intrinsic = nusc.get_sample_data(sd_token)
            
            # Use provided intrinsic if available (for resized images), else original
            camera_intrinsic = intrinsic if intrinsic is not None else original_intrinsic
            
            # print(f"DEBUG: Found {len(boxes)} boxes for {cam_name}")
            
            
            for box in boxes:
                # Filter logic: Draw vehicles (Car) and pedestrians (Human)
                # You can customize this filter
                is_interesting = False
                color = (0, 255, 0) # Green for static
                category_key = None
                display_label = ""
                
                if 'vehicle' in box.name or 'cycle' in box.name:
                    is_interesting = True
                    category_key = 'car'
                    display_label = 'Car'
                elif 'pedestrian' in box.name or 'human' in box.name:
                    is_interesting = True
                    category_key = 'human'
                    display_label = 'Human'
                    
                if not is_interesting:
                    continue
                
                # Check attributes for "Moving"
                ann_token = box.token
                # box.token in get_sample_data boxes matches the annotation token
                if ann_token:
                    try:
                        ann = nusc.get('sample_annotation', ann_token)
                        for attr_token in ann['attribute_tokens']:
                            attr = nusc.get('attribute', attr_token)
                            if 'moving' in attr['name']:
                                color = (0, 0, 255) # Red for moving
                                break
                    except:
                        pass
                
                # Draw box
                # Only draw if visible (at least one corner in front of camera)
                if not box_in_image(box, camera_intrinsic, (img_uint8.shape[1], img_uint8.shape[0]), vis_level=BoxVisibility.ANY):
                    continue

                corners = view_points(box.corners(), camera_intrinsic, normalize=True)[:2, :]
                
                # Check for edge collision (Strictly inside)
                min_x = np.min(corners[0, :])
                max_x = np.max(corners[0, :])
                min_y = np.min(corners[1, :])
                max_y = np.max(corners[1, :])
                
                H, W = img_uint8.shape[:2]
                
                if min_x <= 1 or min_y <= 1 or max_x >= W - 2 or max_y >= H - 2:
                    continue
                
                # Draw lines
                def draw_rect(chem_corn, c):
                    for i in range(4):
                        p1 = tuple(chem_corn[:, i].astype(int))
                        p2 = tuple(chem_corn[:, (i + 1) % 4].astype(int))
                        cv2.line(img_uint8, p1, p2, c, 1)
                        
                        p3 = tuple(chem_corn[:, i + 4].astype(int))
                        p4 = tuple(chem_corn[:, (i + 1) % 4 + 4].astype(int))
                        cv2.line(img_uint8, p3, p4, c, 1)
                        
                        cv2.line(img_uint8, p1, p3, c, 1)

                draw_rect(corners, color)
                # No text/caption drawn

        except Exception as e:
            print(f"Error drawing boxes: {e}")
            
        return img_uint8

    def prep_image(self, image: FloatImage) -> UInt8[np.ndarray, "height width channel"]:

        # Handle batched images.
        if image.ndim == 4:
            image = rearrange(image, "b c h w -> c h (b w)")

        # Handle single-channel images.
        if image.ndim == 2:
            image = rearrange(image, "h w -> () h w")

        # Ensure that there are 3 or 4 channels.
        channel, _, _ = image.shape
        if channel == 1:
            image = repeat(image, "() h w -> c h w", c=3)
        assert image.shape[0] in (3, 4)

        image = (image.detach().clip(min=0, max=1) * 255).type(torch.uint8)
        return rearrange(image, "c h w -> h w c").cpu().numpy()

    @torch.no_grad()
    def compute_reconstruction_metrics(self, inputs, outputs):
        """
        This function computes reconstruction metrics.
        """
        psnr = 0.0
        ssim = 0.0
        lpips = 0.0
        if self.novel_view_mode == 'SF':
            frame_id = 1
        elif self.novel_view_mode == 'MF':
            frame_id = 0
        else:
            raise ValueError(f"Invalid novel view mode: {self.novel_view_mode}")
        for cam in range(self.num_cams):
            rgb_gt = inputs[('color', frame_id, 0)][:, cam, ...]
            image = outputs[('cam', cam)][('gaussian_color', frame_id, 0)]
            psnr += self.compute_psnr(rgb_gt, image).mean()
            ssim += self.compute_ssim(rgb_gt, image).mean()
            lpips += self.compute_lpips(rgb_gt, image).mean()
            
            # Get intrinsic for current camera scaling (batch size 1 assumed for eval)
            K_4x4 = inputs[('K', 0)][0, cam] 
            intrinsic = K_4x4[:3, :3].cpu().numpy()
            
            if self.save_images:
                assert self.eval_batch_size == 1
                if self.novel_view_mode == 'SF':
                    # print('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')
                    self.save_image(image, Path(self.save_path) / inputs['token'][0] / f"{cam}.png", token=inputs['token'][0], cam_idx=cam, intrinsic=intrinsic)
                    self.save_mask(image, Path(self.save_path) / inputs['token'][0] / f"{cam}_mask.png")
                    self.save_image(rgb_gt, Path(self.save_path) / inputs['token'][0] / f"{cam}_gt.png", token=inputs['token'][0], cam_idx=cam, intrinsic=intrinsic)
                    self.save_image(inputs[('color', 0, 0)][:, cam, ...], Path(self.save_path) / inputs['token'][0] / f"{cam}_0_gt.png")
                elif self.novel_view_mode == 'MF':
                    self.save_image(image, Path(self.save_path) / inputs['token'][0] / f"{cam}.png", token=inputs['token'][0], cam_idx=cam, intrinsic=intrinsic)
                    self.save_mask(image, Path(self.save_path) / inputs['token'][0] / f"{cam}_mask.png")
                    self.save_image(rgb_gt, Path(self.save_path) / inputs['token'][0] / f"{cam}_gt.png", token=inputs['token'][0], cam_idx=cam, intrinsic=intrinsic)
                    self.save_image(inputs[('color', -1, 0)][:, cam, ...], Path(self.save_path) / inputs['token'][0] / f"{cam}_prev_gt.png")
                    self.save_image(inputs[('color', 1, 0)][:, cam, ...], Path(self.save_path) / inputs['token'][0] / f"{cam}_next_gt.png")

        psnr /= self.num_cams
        ssim /= self.num_cams
        lpips /= self.num_cams
        return psnr, ssim, lpips
    
    @torch.no_grad()
    def compute_psnr(
        self,
        ground_truth: Float[Tensor, "batch channel height width"],
        predicted: Float[Tensor, "batch channel height width"],
    ) -> Float[Tensor, " batch"]:
        ground_truth = ground_truth.clip(min=0, max=1)
        predicted = predicted.clip(min=0, max=1)
        mse = reduce((ground_truth - predicted) ** 2, "b c h w -> b", "mean")
        return -10 * mse.log10()
    
    @torch.no_grad()
    def compute_lpips(
        self,
        ground_truth: Float[Tensor, "batch channel height width"],
        predicted: Float[Tensor, "batch channel height width"],
    ) -> Float[Tensor, " batch"]:
        value = self.lpips.forward(ground_truth, predicted, normalize=True)
        return value[:, 0, 0, 0]
    
    @torch.no_grad()
    def compute_ssim(
        self,
        ground_truth: Float[Tensor, "batch channel height width"],
        predicted: Float[Tensor, "batch channel height width"],
    ) -> Float[Tensor, " batch"]:
        ssim = [
            structural_similarity(
                gt.detach().cpu().numpy(),
                hat.detach().cpu().numpy(),
                win_size=11,
                gaussian_weights=True,
                channel_axis=0,
                data_range=1.0,
            )
            for gt, hat in zip(ground_truth, predicted)
        ]
        return torch.tensor(ssim, dtype=predicted.dtype, device=predicted.device)
