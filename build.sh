#/bin/bash
IMAGE_NAME=phildue/vslam-jetson-minimal
ARCH=$(uname -m)
IMAGE_NAME="${IMAGE_NAME}-${ARCH}"
docker build . --target developer -t $IMAGE_NAME:dev \
--build-arg UID=$(id -u) \
-f Dockerfile.$ARCH
docker build . --target runtime -t $IMAGE_NAME:runtime \
--build-arg UID=$(id -u) \
-f Dockerfile.$ARCH
