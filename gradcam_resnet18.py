import os
import random
import cv2
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import datasets, transforms, models
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


DATA_DIR = "data"
TEST_DIR = os.path.join(DATA_DIR, "Testing")
CHECKPOINT_PATH = "outputs/checkpoints/best_resnet18.pth"

OUTPUT_DIR = "outputs/gradcam"

IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def denormalize(tensor):
    """
    Transforme une image normalisée ImageNet en image affichable [0, 1].
    """
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    img = tensor.cpu() * std + mean
    img = torch.clamp(img, 0, 1)

    return img


def load_model(num_classes):
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    class_names = checkpoint["class_names"]

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    return model, class_names


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    dataset = datasets.ImageFolder(TEST_DIR, transform=transform)

    model, class_names = load_model(num_classes=len(dataset.classes))

    print("Classes :", class_names)

    # Pour ResNet18, la dernière couche convolutionnelle est layer4[-1]
    target_layers = [model.layer4[-1]]

    cam = GradCAM(
        model=model,
        target_layers=target_layers
    )

    # On prend quelques images au hasard
    indices = random.sample(range(len(dataset)), 12)

    for idx in indices:
        image_tensor, true_label = dataset[idx]
        image_path, _ = dataset.samples[idx]

        input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_label = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0, predicted_label].item()

        # Grad-CAM sur la classe prédite
        targets = [ClassifierOutputTarget(predicted_label)]

        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=targets
        )[0]

        # Image RGB non normalisée pour affichage
        img_denorm = denormalize(image_tensor)
        rgb_img = img_denorm.permute(1, 2, 0).numpy()

        visualization = show_cam_on_image(
            rgb_img,
            grayscale_cam,
            use_rgb=True
        )

        true_class = class_names[true_label]
        pred_class = class_names[predicted_label]

        filename = os.path.basename(image_path)
        save_name = f"{idx}_true-{true_class}_pred-{pred_class}.png"
        save_path = os.path.join(OUTPUT_DIR, save_name)

        plt.figure(figsize=(10, 4))

        plt.subplot(1, 2, 1)
        plt.imshow(rgb_img)
        plt.title(f"Image originale\nVérité : {true_class}")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(visualization)
        plt.title(
            f"Grad-CAM\nPrédit : {pred_class} ({confidence:.2f})"
        )
        plt.axis("off")

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"Sauvegardé : {save_path}")

    print("\nGrad-CAM terminé.")


if __name__ == "__main__":
    main()