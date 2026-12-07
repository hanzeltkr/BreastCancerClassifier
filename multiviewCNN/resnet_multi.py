from utilMultiview import UtilMultiview
from scipy import stats
from sklearn.metrics import f1_score

def main() :
    multiview = False    # Indicate if do multiview or not
    lr_separate = False # Indicate if train left and right separately or not
    swap_aug = False        # Indicate if swap left and right breast during training

    classifier = UtilMultiview()

    # Load dataset
    classifier.load("/raid/mpsych/OMAMA/DATA/data/HQ_StudyLevel_Data/1024x1024_studylevel", 
                    random_seed=10)
    
    # Sample data for test dataset
    classifier.load_test(multiview=multiview)

    # Sample data for train/val dataset
    classifier.sample_data(multiview=multiview, swap_aug=swap_aug)

    
    # Fine-tune
    classifier.setupResnet(multiview=multiview, lr_separate=lr_separate)

    classifier.train()

    classifier.predict(multiview=multiview)


if __name__ == "__main__":
    main()