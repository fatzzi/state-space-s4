import torch

from gclassifier import GalaxyClassifierS4D

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    NUM_CLASSES = 4
    COLORED = False   # change if RGB

    # dummy input
    C = 1 if not COLORED else 3
    x = torch.randn(2, C, 64, 64).to(DEVICE)

    model = GalaxyClassifierS4D(
        num_classes=NUM_CLASSES,
        colored=COLORED
    ).to(DEVICE)

    model.eval()

    with torch.no_grad():
        y = model(x, return_logits=True)

    print("Output shape:", y.shape)


if __name__ == "__main__":
    main()
