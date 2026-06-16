use burn::{
    data::{dataloader::batcher::Batcher, dataset::vision::MnistItem},
    prelude::*,
};
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

#[derive(Clone, Default)]
pub struct MnistBatcher {}

#[derive(Clone, Debug)]
pub struct MnistBatch<B: Backend> {
    pub images: Tensor<B, 3>,
    pub targets: Tensor<B, 1, Int>,
}

impl<B: Backend> Batcher<B, MnistItem, MnistBatch<B>> for MnistBatcher {
    fn batch(&self, items: Vec<MnistItem>, device: &Device<B>) -> MnistBatch<B> {
        let images = items
            .par_iter()
            .map(|item| TensorData::from(item.image).convert::<B::FloatElem>()) //convert image data into a tensor that corresponds to the backend
            .map(|data| Tensor::<B, 2>::from_data(data, device)) //init tensor (i think)
            .map(|tensor| tensor.reshape([1, 28, 28]))
            .map(|tensor| ((tensor / 255) - 0.1307) / 0.3081)
            .collect();

        let targets = items
            .par_iter()
            .map(|item| {
                Tensor::<B, 1, Int>::from_data([(item.label as i64).elem::<B::IntElem>()], device)
            }) //convert the labels into a vec of 1D integer tensors
            .collect();

        let images = Tensor::cat(images, 0); // dimension is [colour intensity, height, width] and dimension 0 is index
        let targets = Tensor::cat(targets, 0); // convert that vec into one lonk tensor
        MnistBatch { images, targets }
    }
}
