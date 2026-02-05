import albumentations as albu
import cv2

def get_training_augmentation():
    """Defines heavy augmentations for training."""
    train_transform = [
        # 1. PASO CRÍTICO: Redimensionar SIEMPRE a 320x320.
        # Esto soluciona el error de tamaños diferentes en el dataset mixto.
        albu.Resize(height=320, width=320, p=1),

        albu.HorizontalFlip(p=0.5),
        
        # Rotaciones y cambios leves
        albu.Affine(
            scale=(0.9, 1.1), 
            translate_percent=(-0.1, 0.1), 
            rotate=(-15, 15),
            border_mode=0, 
            fill=0, 
            p=0.5
        ),

        # Ruido y colores para generalizar mejor
        albu.GaussNoise(p=0.2),
        albu.Perspective(p=0.5),
        
        albu.OneOf(
            [
                albu.CLAHE(p=1),
                albu.RandomBrightnessContrast(p=1),
                albu.RandomGamma(p=1),
            ],
            p=0.9,
        ),

        albu.OneOf(
            [
                albu.Sharpen(p=1),
                albu.Blur(blur_limit=3, p=1),
                albu.MotionBlur(blur_limit=3, p=1),
            ],
            p=0.9,
        ),

        albu.OneOf(
            [
                albu.RandomBrightnessContrast(p=1),
                albu.HueSaturationValue(p=1),
            ],
            p=0.9,
        ),
    ]
    return albu.Compose(train_transform)

def get_validation_augmentation():
    """Resizes validation images."""
    test_transform = [
        albu.Resize(height=448, width=448, p=1)
    ]
    return albu.Compose(test_transform)

def get_preprocessing(preprocessing_fn):
    """Normalizes inputs."""
    _transform = [
        albu.Lambda(image=preprocessing_fn),
        albu.Lambda(image=to_tensor, mask=to_tensor),
    ]
    return albu.Compose(_transform)

def to_tensor(x, **kwargs):
    return x.transpose(2, 0, 1).astype('float32')