#1- Libraries and modules
import numpy as np
import pandas as pd #For analysing data and create visual dataframe
import matplotlib.pyplot as plt #provides a simple, state-based interface for creating a wide variety of static, animated, and interactive visualizations
import seaborn as sns #for creating attractive and informative statistical graphics
import os
import random
import cv2 #Computer vision

import kagglehub

# Download latest version



import tensorflow as tf #DNL
from tensorflow import keras #a user-friendly, high-level Python API for building and training deep learning models
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator #class used for real-time data augmentation and efficient data loading in deep learning projects, particularly for image classification tasks. 
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
#callbacks :used to monitor, control, and optimize a model's behavior during training, evaluation, and inference
#EarlyStopping: automatically stops model training when a monitored validation metric (like loss or accuracy) stops improving for a set number of epochs, preventing overfitting and saving computation time by finding the model's best generalizing point
#ReduceLROnPlateau: often benefit from reducing the learning rate by a factor of 2-10 once learning stagnates. This callback monitors a quantity and if no improvement is seen for a 'patience' number of epochs, the learning rate is reduced
#ModelCheckpoint: used in conjunction with training using model. fit() to save a model or weights (in a checkpoint file) at some interval, so the model or weights can be loaded later to continue the training from the state saved
import warnings #provides a way to issue non-fatal alerts (warnings) about potential issues, deprecated features, or future changes in code, without crashing the program like an exception would
warnings.filterwarnings('ignore') #controls how warnings are handled, allowing you to ignore, display, or turn them into errors, by maintaining a list of rules that match specific warnings
plt.style.use('ggplot')




#2- Fun for organize data
def organize_data_structure(base_dir, categories):
    """
    base_dir:base direction
    """
    for category in categories:
        category_path = os.path.join(base_dir, category)
        if not os.path.exists(category_path):
            os.makedirs(category_path)
            print(f"{category_path} Created")
    return base_dir




#3-Explore data
def explore_dataset(data_dir):
    categories = os.listdir(data_dir) #os.listdir: Give a list that contain direction of files and their subdirections
    print(f"{categories} categories existing!")

    #Count the number of images    
    category_counts = {}
    image_paths = {}
    
    for category in categories:
        category_path = os.path.join(data_dir, category)
        images = os.listdir(category_path)
        category_counts[category] = len(images)
        image_paths[category] = [os.path.join(category_path, img) for img in images]
        
        print(f"'{category}' category: {len(images)} image")
        
        #Display a sample from images
        if len(images) > 0:
            sample_img = random.choice(images)
            sample_path = os.path.join(category_path, sample_img)
            print(f"{sample_img} sample!\n")
    
    #Display the distribution of data
    plt.figure(figsize=(10, 5))
    plt.bar(category_counts.keys(), category_counts.values())
    plt.title('Distribution of data over the categories')
    plt.xlabel('Category')
    plt.ylabel('Images counts')
    plt.show()
    
    return category_counts, image_paths

data_directory = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia") 
train_dir="/https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/train"
val_dir="/https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/val"
test_dir="/https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/test"
category_counts, image_paths = explore_dataset(data_directory)







#4- Classifiate the data into training, testing, validation
def create_data_generators(data_dir, img_size=(224, 224), batch_size=32):
                                     #img_size=(ًWidth, Height)
    #Generator for training data
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2, #Use 20% for validation
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2, #Cut range
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest' #The empty space is filled with the nearest pixel value from the boundary of the image
    )
    
    
    #Generator for training
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        color_mode='grayscale',  #For x-ray
        shuffle=True
    )
    
    #Generator for validate data
    validation_generator = train_datagen.flow_from_directory( #preprocessing function to read image form directory.
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical', #type of label arrays that are returned (2D)
        subset='validation', #Indicates that this function is used for validation
        color_mode='grayscale',
        shuffle=False #the process of randomly reordering the elements of a sequence (Function from random module)
    )
    
    #Generator for testing data without data increasing
    test_datagen = ImageDataGenerator(rescale=1./255)

    test_generator = test_datagen.flow_from_directory(
        test_dir,  # This should point to your separate TEST folder
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        color_mode='grayscale',
        shuffle=False  # Usually False for testing to keep order
    )

    print(f"{len(train_generator.class_indices)} Counts of generators of training data!\n")
    print(f"{train_generator.class_indices} Generators of training data!\n")
    
    return train_generator, validation_generator,test_generator

train_gen, val_gen, test_gen = create_data_generators(data_directory)




#5- Build CNN model
def create_cnn_model(input_shape=(224, 224, 1), num_classes=2):
    #input_shape=(Width, Height, One direction of flow)==> Gray color of the image
    model = models.Sequential(#Because the output of one layer is the input of next layer
    #The strucure of Flow: [Input] → [Conv Blocks] → [Flatten] → [Dense Layers] → [Output]
        [
        #1- First operatin is input (Images)
        layers.Input(shape=input_shape),
        
        #First block (32 filters) , Each filter is 9 pixels(3,3)
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        #activation='relu' ==> Activatin function(   f(x)=max(0,x)   ) that make every negative value zero
        #f(x)=max(0,x) ==> x is input
        #padding='same' ==> add numbers for make the size of image after convolution(التفاف) same to original image
        layers.BatchNormalization(), #Functin for level up the speed of training by making the values of before output the same(mean=0, variance=1)
        #BatchNormalization:Let more fast learining rate, decrease Internal Covariate(Changing) Shift
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),#Dropout 20% from NN randomly during training for prevent it to be specialized for specifec features and fore it train on different features
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),
        
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.5),
        
        layers.Flatten(), # (14(After last pooling for width), 14(After last pooling for height), 256(Degree of total color)) → 14×14×256 = 50176 feature
        
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(256, activation='relu'),
        #Dense is for classification of fully connected!
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(num_classes, activation='softmax')
        #num_classes(Number of NN):  layers.Dense(512, activation='relu') and layers.Dense(256, activation='relu')
    ]
    )
    
    return model

#Create Model
input_shape = (224, 224, 1)  #(First class -First NN- , Second class -Second NN- , One output -One classification-)
#(224, 224, 1): for gray images , (224, 224, 3): for colored images
num_classes = 2 #The classes (Normal,Unnormal)
model = create_cnn_model(input_shape, num_classes)

model.summary()




#6- Compile and optimzing The model 
def compile_model(model, learning_rate=0.001): #0.001: the default
    #learning_rate: The size of step for updating weights of ML
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
                                 #Adam:Advanced Algorithm compine between (RMSProp) and (AdaCrad) advantages for better optimizing
    
    model.compile(#التجميع
        optimizer=optimizer,# How to update the weight
        loss='categorical_crossentropy',#How to measure the errors
        #categorical_crossentropy: This Loss function count the difference between the expected values of various categoreis and the real values of those cagegories
        ##categorical_crossentropy: Ideal for classification of various types of data
        metrics=[ #How ot measure the performence
            'accuracy',# (TP + TN) / (TP + TN + FP + FN)
                       #TP: Ture positive: عدد الحالات التي تنبأ بها النموذج إيجابيًا وكانت إيجابية فعلًا
                       #TN: Ture negative: عدد الحالات التي تنبأ بها النموذج سلبيًا وكانت سلبية فعلًا.
                       #FP: False Positive:  عدد الحالات التي تنبأ بها النموذج إيجابيًا ولكنها كانت سلبية في الواقع.فعلًا.
                       #FN: False Negative:عدد الحالات التي تنبأ بها النموذج سلبيًا ولكنها كانت إيجابية في الواقع..
                       #(TP + TN)==> True prediction
                       #(TP + TN + FP + FN)==> Total categories
            tf.keras.metrics.Precision(name='precision'), #الدقة
            #TP / (TP + FP) تقيس مدى موثوقية النموذج عند تصنيف عينة على أنها إيجابية

            tf.keras.metrics.Recall(name='recall'),# الاستدعاء
            #For sensitivity
            #TPR ==> TP / (TP + FN) قدرة النموذج على اكتشاف جميع العينات الإيجابية

            tf.keras.metrics.AUC(name='auc')# AUC: Is a value between 0 and 1(The closer the value is to 1, the better performance)
            #ROC(Receiver Operating Characteristic): Graphical representation that compares between the true positive values(Real values) with the false positive values(Fake values) 
            #AUC(Area Under the Curve) 
            #The Image: https://www.google.com/search?sca_esv=c18e17d2c1e631b6&rlz=1C1ONGR_enYE1144YE1144&sxsrf=AE3TifNCPNORZpuEwPHlk70ELoAVQuFadA:1766465130014&udm=2&fbs=AIIjpHzXQWR-Nm1i6zSmUG2nsPi8RPW20TR9zLdleEcKucOFmLgNzWAupghBKMVptoz7Q43D3hTOWPN_-nUq_g5oM_SmzJFCFsnHTLQwsyAWw3HONbvWRPh8NLfTS_pHgJRct_DIT5NUfp-6SNZ2VmSnMOsXKJRXtdgF0zt5OaW4iYp-wxbHot_MtVDnI7z1Izh0jzBFvlbt7PkeEI_2dOZPU2FdjCQsVw&q=AUC&sa=X&ved=2ahUKEwiAsdS089KRAxXlAtsEHb7lE5EQtKgLegQIFRAB#vhid=zV-RVocCXKiGoM&vssid=mosaic

        ]
    )
    
    print("The compiling is successed!\n")
    return model

#Compiling
model = compile_model(model, learning_rate=0.0001) #0.0001: Carefully updates(More training)




#7- Callbacks:For monitor the performance during training the model by using keras.
def create_callbacks(model_name='xray_classifier'):
    #Checkpoint for the most good trained model version
    checkpoint_callback = ModelCheckpoint(
        filepath=f'best_{model_name}.h5',# The path of saving the most good model version
        monitor='val_accuracy',# The type of monitor that monitor the accuracy of validation
        mode='max',# Save when the monitered value reaches the max level
        save_best_only=True,
        verbose=1# Show messages when save the model
    )
    
    # Early stop point for prevent overfitting
    early_stopping = EarlyStopping(
        monitor='val_loss',# Monitor when the validation is gonna loss
        patience=15,# Before the stopping, wait 15 turns if there is not any optimizing
        restore_best_weights=True,
        verbose=1# Show message when it stop
    )
    
    # Decrease the learning rate when the preformance is stable
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=0.00001,#Minimum learinig rate
        verbose=1# Show message when the learning rate begin decrease!
    )
    
    callbacks = [checkpoint_callback, early_stopping, reduce_lr]
    return callbacks

#Create callbacks
callbacks = create_callbacks('chest_xray_cnn')





#8- Train the model 
def train_model(model, train_generator, validation_generator, epochs=50):
    print("Start train the model:\n")
    
    # Training steps
    train_steps = train_generator.n // train_generator.batch_size
    val_steps = validation_generator.n // validation_generator.batch_size
    
    if train_generator.n % train_generator.batch_size != 0:
        train_steps += 1
    if validation_generator.n % validation_generator.batch_size != 0:
        val_steps += 1
    
    print(f"Training steps: {train_steps}")
    print(f"Validation steps: {val_steps}")
    
    # Start training
    history = model.fit(#Keras function for training by epochs
                        #epoch:  One complete cycle where the entire training dataset is fed through the model for learning and parameter updates
        train_generator,#Feed the data for training as batches
        steps_per_epoch=train_steps,
        validation_data=validation_generator,
        validation_steps=val_steps,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    return history

# تدريب النموذج (تأكد من وجود مولدات البيانات أولاً)
history = train_model(model, train_generator, validation_generator, epochs=30)





#9- Evaluate the model
def evaluate_model(model, test_generator):
    print("Evaluate the model on test data:\n")
    
    # Caclates testing steps
    test_steps = test_generator.n // test_generator.batch_size
    if test_generator.n % test_generator.batch_size != 0:
        test_steps += 1
    
    # Evaluate the model
    evaluation = model.evaluate(test_generator, steps=test_steps, verbose=1)
    
    # Display evaluation result
    metrics_names = model.metrics_names
    for name, value in zip(metrics_names, evaluation):
        print(f"{name}: {value:.4f}")
    
    return evaluation

def plot_training_history(history):
    """
    Graphical drawing for history training
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    #figsize=(width, heigh)
    
    #Accuracy of training and validation
    axes[0, 0].plot(history.history['accuracy'], label='Training accuracy')
    axes[0, 0].plot(history.history['val_accuracy'], label='Validation accuracy')
    axes[0, 0].set_title('Model accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()# Expelanaion key
    axes[0, 0].grid(True)#Horizontal and vertical lines behind the data in the graph
    
    # Training and validation loss
    axes[0, 1].plot(history.history['loss'], label='Training loss')
    axes[0, 1].plot(history.history['val_loss'], label='Validation loss')
    axes[0, 1].set_title('Model')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    #precision
    if 'precision' in history.history and 'val_precision' in history.history:
        axes[1, 0].plot(history.history['precision'], label='Model precision')
        axes[1, 0].plot(history.history['val_precision'], label='Validation precision')
        axes[1, 0].set_title('Model precision')
        axes[1, 0].set_xlabel('Ephoc')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
    
    if 'recall' in history.history and 'val_recall' in history.history:
        axes[1, 1].plot(history.history['recall'], label='Training recall')
        axes[1, 1].plot(history.history['val_recall'], label='Validation recall')
        axes[1, 1].set_title('Model recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.show()

evaluation_results = evaluate_model(model, test_generator)
plot_training_history(history)




#10- Prediction and classification
def predict_single_image(model, image_path, img_size=(224, 224)):
    """
    Prediction for single image
    """
    # تحميل الصورة
    img = keras.preprocessing.image.load_img(
        image_path, 
        target_size=img_size, 
        color_mode='grayscale'
    )
    
    # Convert the image into array
    img_array = keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)# Expanding the array
    img_array = img_array / 255.0  
    
    # Prediction
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])#aramax: maximmum vector in array
    confidence = np.max(predictions[0])
    
    return predicted_class, confidence, predictions

def visualize_predictions(model, test_generator, class_names, num_samples=5):
    """
    Display some samples from predictions
    """
    # From testing samples
    test_images, test_labels = next(test_generator)# Get the next batch
    
    # Prediction
    predictions = model.predict(test_images)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(test_labels, axis=1)
    
    # Display samples
    fig, axes = plt.subplots(1, num_samples, figsize=(20, 5))
    
    for i in range(num_samples):
        ax = axes[i]
        ax.imshow(test_images[i].squeeze(), cmap='gray')
        #imshow: Show image of test images
        #.squeeze: Remove any dimension its value is 1
        #cmap: use this color
        
        predicted_label = class_names[predicted_classes[i]]
        true_label = class_names[true_classes[i]]
        confidence = np.max(predictions[i])
        
        # colloring the title
        color = 'green' if predicted_classes[i] == true_classes[i] else 'red'
        
        ax.set_title(f"True {true_label}\n Predicted {predicted_label}\n confidence {confidence:.2%}", 
                    color=color)
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()



#11- Save and load the model
def save_model(model, model_name='xray_classifier'):
    #Save the model
    model.save(f'{model_name}_full.h5')
    print(f"The model saved in {model_name}_full.h5")
    
    # Save weights
    model.save_weights(f'{model_name}_weights.h5')
    print(f"The weights saved in {model_name}_weights.h5")
    
    # Save the model as json
    model_json = model.to_json()
    with open(f'{model_name}_architecture.json', 'w') as json_file:
        json_file.write(model_json)
    print(f"The model architecture saved in {model_name}_architecture.json")

def load_model(model_name='xray_classifier'):
    #Load the saved model
    loaded_model = keras.models.load_model(f'{model_name}_full.h5')
    print(f"The model {model_name}_full.h5 is loaded!")
    return loaded_model




#12- Main application
def main():
    print("=" * 60)
    
    # الخطوة 1: إعداد المسارات (عدلها حسب بياناتك)
    # بيانات مثال (ستحتاج لتعديل هذه المسارات)
    base_data_path = "/path/to/your/xray/dataset"
    train_dir = os.path.join(base_data_path, "train")
    test_dir = os.path.join(base_data_path, "test")
    

    explore_dataset(train_dir)
    

    train_gen, val_gen = create_data_generators(train_dir)
    test_gen, _ = create_data_generators(test_dir, augment=False)
    
    model = create_cnn_model()
    
    model = compile_model(model)
    
    callbacks = create_callbacks()
    
    history = train_model(model, train_gen, val_gen, epochs=30)
    
    evaluation = evaluate_model(model, test_gen)
    plot_training_history(history)
    
    save_model(model)
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()



#12
def advanced_tips():
    """
    Advanced tips for improving model performance
    """
    tips = """
    Tips for improving X-ray image classification models:

    1. **Data Balancing**:
       - Use resampling techniques (Oversampling/Undersampling)
       - Apply class weights during training

    2. **Data Augmentation**:
       - Apply more diverse transformations
       - Use Mixup or CutMix techniques

    3. **Model Optimization**:
       - Use Transfer Learning with pre-trained models (e.g., VGG16, ResNet50)
       - Implement Attention Mechanisms
       - Use Depthwise Separable Convolutions

    4. **Training**:
       - Use Cosine Annealing for learning rate scheduling
       - Apply Gradient Accumulation for small batches
       - Implement Label Smoothing

    5. **Post-processing**:
       - Apply Model Ensembling
       - Use Test-Time Augmentation (TTA)
       - Adjust classification thresholds based on Precision-Recall curve

    6. **Evaluation**:
       - Use multiple metrics (F1-score, AUC-ROC, AUC-PR)
       - Analyze confusion matrix
       - Conduct error analysis

    7. **Interpretability**:
       - Use Grad-CAM to visualize attention regions
       - Analyze what the model learns

    8. **Deployment**:
       - Convert model to TensorFlow Lite for mobile applications
       - Use TensorFlow Serving for server deployment
    """
    print(tips)

# Call the tips function
advanced_tips()    