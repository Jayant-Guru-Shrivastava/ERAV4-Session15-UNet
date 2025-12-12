import os
import urllib.request
import tarfile

DATA_DIR = "data"
IMAGES_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"
ANNOTATIONS_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz"

def download_url(url, output_path):
    print(f"Downloading {url}...")
    urllib.request.urlretrieve(url, filename=output_path)

def extract_tar(tar_path, output_dir):
    if tar_path.endswith("tar.gz"):
        tar = tarfile.open(tar_path, "r:gz")
        tar.extractall(path=output_dir)
        tar.close()
        print(f"Extracted {tar_path} to {output_dir}")

def main():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    images_tar = os.path.join(DATA_DIR, "images.tar.gz")
    annotations_tar = os.path.join(DATA_DIR, "annotations.tar.gz")

    if not os.path.exists(images_tar):
        print("Downloading images...")
        download_url(IMAGES_URL, images_tar)
    else:
        print("Images tar already exists.")

    if not os.path.exists(annotations_tar):
        print("Downloading annotations...")
        download_url(ANNOTATIONS_URL, annotations_tar)
    else:
        print("Annotations tar already exists.")

    print("Extracting...")
    extract_tar(images_tar, DATA_DIR)
    extract_tar(annotations_tar, DATA_DIR)

    print("Done!")

if __name__ == "__main__":
    main()
