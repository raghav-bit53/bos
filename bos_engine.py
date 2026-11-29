import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

class BOSEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        weights = Raft_Small_Weights.DEFAULT
        self.model = raft_small(weights=weights, progress=False).to(self.device)
        self.model.eval()
        # DELETED: self.transforms = weights.transforms() 
        # (This was silently warping the frames and causing the yellow screen)

    def process_frames(self, ref_bgr: np.ndarray, live_bgr: np.ndarray, min_area: int = 150):
        # 1. Convert to RGB and Float32 tensors
        img1 = torch.from_numpy(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()
        img2 = torch.from_numpy(cv2.cvtColor(live_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()
        
        # 2. MANUAL NORMALIZATION: Force the exact [-1, 1] range RAFT requires.
        # This completely bypasses the buggy PyTorch transforms and guarantees 1:1 pixel alignment.
        img1 = 2 * (img1 / 255.0) - 1.0
        img2 = 2 * (img2 / 255.0) - 1.0

        img1, img2 = img1.unsqueeze(0).to(self.device), img2.unsqueeze(0).to(self.device)

        # 3. Safe padding to ensure dimensions are multiples of 8
        pad_h = (8 - img1.shape[-2] % 8) % 8
        pad_w = (8 - img1.shape[-1] % 8) % 8
        
        if pad_h > 0 or pad_w > 0:
            img1 = torch.nn.functional.pad(img1, (0, pad_w, 0, pad_h), mode="replicate")
            img2 = torch.nn.functional.pad(img2, (0, pad_w, 0, pad_h), mode="replicate")
            
        # 4. Neural Network Inference
        with torch.no_grad():
            flow = self.model(img1, img2)[-1]
            
        # 5. Extract flow magnitude
        h_orig, w_orig = ref_bgr.shape[:2]
        flow_np = flow[0, :, :h_orig, :w_orig].permute(1, 2, 0).cpu().numpy()
        dx, dy = flow_np[..., 0], flow_np[..., 1]
        magnitude = np.sqrt(dx**2 + dy**2)
        
        # 6. Standard Math Filter (Now that the AI is no longer blinded by the transform)
        noise_threshold = 1.0  # Safe baseline
        sensitivity = 20.0     # Multiplier to highlight the gas leak
        
        magnitude[magnitude < noise_threshold] = 0
        scaled_mag = np.clip(magnitude * sensitivity, 0, 255).astype(np.uint8)
        
        heatmap = cv2.applyColorMap(scaled_mag, cv2.COLORMAP_INFERNO)
        
        # 7. Draw Green Bounding Boxes
        _, thresh = cv2.threshold(scaled_mag, 40, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= min_area:
                x, y, w, h = cv2.boundingRect(cnt)
                confidence = min(float(np.mean(scaled_mag[y:y+h, x:x+w])) / 255.0, 1.0)
                detections.append({"bbox": [x, y, w, h], "area": area, "confidence": confidence})
                cv2.rectangle(heatmap, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
        return heatmap, detections
