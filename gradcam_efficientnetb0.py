import os
import random
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torchvision import datasets, transforms, models
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


DATA_DIR = "data"
TEST_DIR = os.path.join(DATA_DIR, "Testing")

CHECKPOINT_PATH = "outputs/checkpoints/best_efficientnet_b0.pth"
OUTPUT_DIR = "outputs/gradcam_efficientnet_b0"

IMAGE_SIZE = 224
NUM_IMAGES = 12

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def denormalize(tensor):
    """
    Convertit une image normalisée ImageNet en image affichable entre 0 et 1.
    """
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    img = tensor.cpu() * std + mean
    img = torch.clamp(img, 0, 1)

    return img


def load_efficientnet_b0(num_classes):
    """
    Charge EfficientNet-B0 avec la dernière couche adaptée au nombre de classes.
    """
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

    class_names = checkpoint["class_names"]

    model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    return model, class_names


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Device utilisé :", DEVICE)

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    dataset = datasets.ImageFolder(TEST_DIR, transform=transform)

    model, class_names = load_efficientnet_b0(num_classes=len(dataset.classes))

    print("Classes :", class_names)
    print("Nombre d'images de test :", len(dataset))

    # Pour EfficientNet-B0, on utilise la dernière partie convolutionnelle.
    target_layers = [model.features[-1]]

    cam = GradCAM(
        model=model,
        target_layers=target_layers
    )

    indices = random.sample(range(len(dataset)), min(NUM_IMAGES, len(dataset)))

    for idx in indices:
        image_tensor, true_label = dataset[idx]
        image_path, _ = dataset.samples[idx]

        input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)

            predicted_label = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0, predicted_label].item()

        targets = [ClassifierOutputTarget(predicted_label)]

        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=targets
        )[0]

        img_denorm = denormalize(image_tensor)
        rgb_img = img_denorm.permute(1, 2, 0).numpy()
        rgb_img = np.float32(rgb_img)

        visualization = show_cam_on_image(
            rgb_img,
            grayscale_cam,
            use_rgb=True
        )

        true_class = class_names[true_label]
        pred_class = class_names[predicted_label]

        save_name = f"{idx}_true-{true_class}_pred-{pred_class}.png"
        save_path = os.path.join(OUTPUT_DIR, save_name)

        plt.figure(figsize=(10, 4))

        plt.subplot(1, 2, 1)
        plt.imshow(rgb_img)
        plt.title(f"Image originale\nVérité : {true_class}")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(visualization)
        plt.title(f"Grad-CAM EfficientNet-B0\nPrédit : {pred_class} ({confidence:.2f})")
        plt.axis("off")

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"Sauvegardé : {save_path}")

    print("\nGrad-CAM EfficientNet-B0 terminé.")


if __name__ == "__main__":
    main()