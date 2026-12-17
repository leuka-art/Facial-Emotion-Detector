import matplotlib.pyplot as plt
from captum.attr import LayerGradCam, LayerAttribution


def grad_cam(model, layer, image, device):
    gradcam = LayerGradCam(model, layer)
    model.eval()
    model.to(device)
    im = image.to(device)
    out = model(im)
    class_id = out.argmax(dim=1).item()
    attribution = gradcam.attribute(im, class_id, relu_attributions=True)
    cam = LayerAttribution.interpolate(attribution, im.shape[2:], interpolate_mode='bilinear')
    return im, cam, class_id


def grad_cam_plot(im, cam, class_id, true):
    plt.figure(figsize=(6, 6))
    plt.imshow(im[0, 0].cpu(), cmap='turbo')
    plt.imshow(cam[0, 0].detach().cpu(), cmap='turbo', alpha=0.4)
    plt.title(f"Predicted class: {class_id}, True class: {true}")
    plt.axis('off')
    plt.show()
