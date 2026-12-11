import keras, subprocess, gc, os, datetime, numpy as np, tensorflow as tf, re, pandas as pd
from keras import layers, datasets, layers, models, losses

def load_mnist():
    """
    Load MNIST dataset, normalize, and pad it.
    Returns:
        x_train, y_train, x_test, y_test
    """
    # Download MNIST Dataset
    (x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()
    # Add padding 2x2 and trnasform input into floating point
    x_train = tf.pad(x_train, [[0, 0], [2, 2], [2, 2]]) / 255
    x_test = tf.pad(x_test, [[0, 0], [2, 2], [2, 2]]) / 255
    x_train = tf.expand_dims(x_train, axis=3, name=None)
    x_test = tf.expand_dims(x_test, axis=3, name=None)
    print(f'Imported padded and normalized dataset with shape: Train {x_train.shape} Test {x_test.shape}')
    return x_train, y_train, x_test, y_test
    
def load_fashionmnist():
    """
    Load Fashion MNIST dataset and normalize, and pad it.
    Returns:
        x_train, y_train, x_test, y_test
    """
    # Download Fashion MNIST Dataset
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    
    # Add padding 2x2 and trnasform input into floating point
    x_train = tf.pad(x_train, [[0, 0], [2, 2], [2, 2]]) / 255
    x_test = tf.pad(x_test, [[0, 0], [2, 2], [2, 2]]) / 255
    x_train = tf.expand_dims(x_train, axis=3, name=None)
    x_test = tf.expand_dims(x_test, axis=3, name=None)
    print(f'Imported padded and normalized dataset with shape: Train {x_train.shape} Test {x_test.shape}')
    return x_train, y_train, x_test, y_test

def load_flowers():
    """
    Load Flowers dataset and normalize it.
    Returns:
        x_train, y_train, x_test, y_test
    """
    # Download Flowers Dataset
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.load_data()
    print(f'Imported dataset with shape: Train {x_train.shape} Test {x_test.shape}')
    return x_train, y_train, x_test, y_test

def create_subset(number_of_samples, x_train, y_train, x_test, y_test):
    """
    Creates a subset of a loaded dataset. (Not random! - From the start of the dataset)
    Args:
        number_of_samples: Number of samples desired in the subset.
        x_train, y_train: Training data.
        x_test, y_test: Testing data.
    Returns:
        x_train_sub, x_test_sub, y_train_sub, y_test_sub
    """
    x_test_sub = x_test[-number_of_samples:,:,:,:]
    y_test_sub = y_test[-number_of_samples:]
    x_train_sub = x_train[:-number_of_samples,:,:,:]
    y_train_sub = y_train[:-number_of_samples]
    return x_train_sub, x_test_sub, y_train_sub, y_test_sub

def load_model_weights(model, model_name):
    """
    Loads the weight into a already defined architecture.
    Args:
        model: The previously built model.
        model_name: Name of the model.
    """         
    # Load weghts if file exists
    if os.path.exists(model_name + '.weights.h5'):
        model.load_weights(model_name + '.weights.h5')
        print("Loaded trained weights.")
    else:
        print("No previous trained weights found.")

def standard_training_2024(model, model_name, x_train, y_train, batch_size=64, epochs=100):
    """
    Train the model on the given data.
    Save model weights, and model architecture. 
    Used for PRDC2024 and VTS2025.
    Args:
        model: The model to be trained.
        model_name: Name of the model.
        x_train, y_train: Training data.
        epochs: Number of epochs to train.
        batch_size:
    Returns:
        History object containing the training history.
    """
    # Create a callback that saves the model's weights
    cp_callback = tf.keras.callbacks.ModelCheckpoint(filepath=model_name+'.weights.h5', save_weights_only=True, verbose=1)
    
    # Setupt TensorBoard to follow training
    log_dir = "../_logs/" + model_name + '_' + datetime.datetime.now().strftime("%Y%m%d-%H%M%S") # Create a unique log directory
    tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)
    print(f"To open Tensorboard, run on terminal \"tensorboard --logdir _logs\", then open \"http://localhost:6006/\" and select \"{log_dir}\"")
    
    # Watch for overfitting and training convergence
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    # Setup compiler configurations
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), 
                  loss=losses.sparse_categorical_crossentropy, 
                  metrics=['accuracy'])
    
    # Train
    history = model.fit(x_train, y_train, 
                        batch_size=batch_size, 
                        epochs=epochs, 
                        validation_split=0.1, 
                        callbacks=[cp_callback, tensorboard_callback, early_stopping])
    model.save(model_name+'.keras')
    print(f"Model file \"{model_name + '.keras'}\" and weights file \"{model_name + '.weights.h5'}\" generated successfully.")
    return history
    
def evaluate_model(model, x_test, y_test):
    """
    Evaluate the model on the test dataset.
    Args:
        model: The trained model.
        x_test, y_test: The test data.
    Returns:
        Evaluation results (loss and accuracy).
    """
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), 
                  loss=losses.sparse_categorical_crossentropy, 
                  metrics=['accuracy'])
    loss, accuracy = model.evaluate(x_test, y_test)
    return loss, accuracy

def model_quantize_int8(model, model_name, x_test):
    """
    Creates a quantized representative subset.
    Quantize the model for 8bits. Only supported functions will be quantized.
    Save quantized tflite model.
    Args:
        model: The trained model.
        model_name: Name of the model.
        x_test: The test data.
    Returns:
        8-bit quantized model.
    """
    # TensorFlow Lite needs a representative dataset in order to determine the correct quantization parameters
    def representative_dataset():
      for data in tf.data.Dataset.from_tensor_slices((x_test)).batch(1).take(100):
        yield [tf.dtypes.cast(data, tf.float32)]     

    # Quantization parameters
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
        tf.lite.OpsSet.SELECT_TF_OPS
    ]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    # Convert the model
    tflite_model = converter.convert()
    
    # Save the quantized model
    with open(model_name + '.tflite', 'wb') as f:
        f.write(tflite_model)
    print(f"Quantized model file \"{model_name + '.tflite'}\" generated successfully.")
    return tflite_model

def model_export_cc(model_name):
    """
    Writes the .tflite flatbuffer as an array in a .cc file.
    Args:
        model_name: Name of the model.
    """
    command = ["xxd", "-i", model_name+'.tflite']
    with open(model_name + '.cc', "w") as outfile:
        result = subprocess.run(command, stdout=outfile, text=True)
        if result.returncode == 0:
            print(f"C array file \"{model_name + '.cc'}\" generated successfully.")
        else:
            print("Error generating file.")
            

def evaluate_model_quantized(model_name, x_test, y_test):
    """
    Evaluate the quantized model on the test dataset.
    Args:
        model_name: Name of the model.
        x_test: Test data inputs.
        y_test: Test data labels.
    Returns:
        Evaluation results (accuracy and loss).
    """
    # Load the quantized model
    interpreter = tf.lite.Interpreter(model_name + '.tflite')
    interpreter.allocate_tensors()

    # Get input and output tensor details
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    # Check quantization parameters
    input_scale, input_zero_point = input_details["quantization"]
    output_scale, output_zero_point = output_details["quantization"]
    print(f"Input scale: {input_scale}, Input zero point: {input_zero_point}")
    print(f"Output scale: {output_scale}, Output zero point: {output_zero_point}")

    # Initialize variables for accuracy and loss calculation
    correct_predictions = 0
    total_predictions = len(x_test)
    total_loss = 0.0  # To accumulate the loss

    # Define loss function (cross-entropy)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    # Loop over the entire validation set (one sample at a time)
    for i in range(total_predictions):
        # Prepare a single image for the model (reshape to match input size)
        img = x_test[i:i+1]  # Shape (1, 32, 32, 3)

        # Quantize the input (scale and zero point adjustment)
        quantized_val = tf.cast(img / input_scale + input_zero_point, tf.int8)

        # Run the model with the quantized input
        interpreter.set_tensor(input_details["index"], quantized_val.numpy())
        interpreter.invoke()

        # Get the quantized logits (output tensor)
        outputs = interpreter.get_tensor(output_details["index"])

        # Reverse the quantization for the logits (convert back to float)
        outputs_float = (tf.cast(outputs, tf.float32) - output_zero_point) * output_scale

        # Apply softmax to get probabilities
        outputs_prob = tf.nn.softmax(outputs_float, axis=-1)

        # Get the predicted class (index of the max probability)
        quantized_pred = tf.argmax(outputs_prob, axis=1)

        # Check if the prediction matches the true label
        if quantized_pred.numpy()[0] == y_test[i]:
            correct_predictions += 1

        # Calculate loss for this sample and accumulate it
        loss = loss_fn(y_test[i:i+1], outputs_float)  # Use the raw logits for loss calculation
        total_loss += loss.numpy()

    # Calculate accuracy and average loss
    accuracy = (correct_predictions / total_predictions) * 100
    avg_loss = total_loss / total_predictions  # Compute average loss

    print(f"Quantized model accuracy on validation set: {accuracy:.02f}%")
    print(f"Quantized model average loss on validation set: {avg_loss:.4f}")

    return avg_loss, accuracy

def write_tensor_lookup_table(model_name):
    """
    Prints a list of tensors on the quantized model.
    Searches for Convolutional and Fully Connected Layers in the quantized model C array.
    Writes their initial position and length on an array at the end of the model .cc file.
    Args:
        model_name: Name of the model.
    """
    # Ensure model_path is defined
    if not os.path.exists(model_name + ".tflite"):
        print(f"Model file not found: {model_name + '.tflite'}")
        return
    
    # Initialize the TFLite interpreter
    interpreter = tf.lite.Interpreter(model_path=model_name + ".tflite")
    interpreter.allocate_tensors()  # Allocate tensors
    
    # Check tensor allocation
    tensor_details = interpreter.get_tensor_details()
    if not tensor_details:
        print("Tensor details are empty after allocation.")
        return
    else:
        print(f"Number of tensors allocated: {len(tensor_details)}")
    
    def find_hex_string(file_path, hex_string):
        hex_bytes = bytes.fromhex(hex_string)
        hex_length = len(hex_bytes)
        print(f"The length of the hex string is: {hex_length}")
        
        with open(file_path, 'rb') as file:
            binary_data = file.read()
            position = binary_data.find(hex_bytes)
            print(f"The position of the hex string is: {position}")
            
            return position if position != -1 else None
    
    # Start writing to the output file
    with open(model_name + '.cc', "a") as outfile:
        outfile.write('uint8_t tensor_lookup_table[] = {\n')  # Declare the array for the lookup table
    
        
        
        # Automatically identify Convolutional (Conv2D) and Fully Connected (MatMul) weight layers
        parameter_tensors = []
        i = 0
        for detail in tensor_details:
            layer_name = detail['name']  # Get the full layer name
            #print(f"Checking layer {i}: {layer_name}")  # Debugging output
            if ('Conv2D' in layer_name or 'MatMul' in layer_name) and ('ReadVariableOp' not in layer_name and 'BiasAdd' not in layer_name):
                parameter_tensors.append(detail['index']) # Exclude additional tensors that does not concert weights (ReadVariableOp and BiasAdd)
            i+=1
    
        # Check if at any tensor was found
        if not parameter_tensors:
            print("No Convolutional (Conv2D) or Fully Connected (MatMul) layers found.")
            return
        print("Check if all the desired target layers were be included in the lookup table:")
        for i in parameter_tensors:
            detail = tensor_details[i]
            print(f'Index: {detail["index"]}\t '
                  f'Name: {detail["name"]}\t '
                  f'Shape: {detail["shape"]}')
            
            # Get the target tensor and convert it to hex
            target_tensor = interpreter.get_tensor(i)
            target_tensor_hex = target_tensor.tobytes().hex()
            print(f'Beginning hex on flatbuffer: {target_tensor_hex[0:32]}')
            
            # Find the position of the hex string in the model file
            position = find_hex_string(model_name + ".tflite", target_tensor_hex)
            
            # Write the tensor details to the output file
            if position is not None:
               outfile.write(f'{{{detail["index"]}, {position}, {len(target_tensor_hex) // 2}}},\n')
    
        outfile.write('};\n // Tensor Index (Target), Position, Lenght')  # Close the array

def generate_quantized_subset(model_name, dataset_name, number_of_samples, x_test, y_test):
    """
    Quantize the dataset.
    Save as .bin and .h.
    Add an array containing the labels to the end of the header.
    Args:
        model_name: Name of the model.
        dataset_name: Name of the dataset.
        number_of_samples: Desired samples in the subset. (Not random! - From the start of the dataset)
        x_test: Test data inputs.
        y_test: Test data labels.
    """
    total_predictions = len(x_test)
    
    # Load the quantized model
    interpreter = tf.lite.Interpreter(model_name + '.tflite')
    interpreter.allocate_tensors()

    # Get input and output tensor details
    input_details = interpreter.get_input_details()[0]

    # Check quantization parameters
    input_scale, input_zero_point = input_details["quantization"]
    
    # Loop over the entire validation set (one sample at a time)
    for i in range(total_predictions):
        # Prepare a single image for the model (reshape to match input size)
        img = x_test[i:i+1]  # Shape (1, 32, 32, 3)
        
        # Quantize the input (scale and zero point adjustment)
        quantized_val = tf.cast(img / input_scale + input_zero_point, tf.int8)
    
    image = quantized_val[:number_of_samples]
    
    with open('../_datasets/' + dataset_name + '.bin', 'wb') as f:
      f.write(bytearray(image))

    # Transform .bin to .h
    command = ["xxd", "-i", '../_datasets/' + dataset_name + '.bin']
    with open('../_datasets/' + dataset_name + '.h', "w") as outfile:
        result = subprocess.run(command, stdout=outfile, text=True)
        if result.returncode == 0:
            print(f"Header file '{'../_datasets/' + dataset_name + '.h'}' generated successfully.")
        else:
            print("Error generating header file.")
        
    # Flatten the list if necessary (in case y_test contains lists inside)
    labels_string = "const int labels[{}] = {{{}}}".format(number_of_samples, ', '.join(str(x) for x in y_test[:100]))
    with open('../_datasets/' + dataset_name + '.h', "a") as outfile:
        outfile.write(labels_string)

def process_fault_data(data):
    # Updated regex to account for optional spaces and the format of the targets
    targets = re.findall(r'--\s*Target\s*(\d+):\s*Masked:\s*(\d+)\s*\|\s*MFR:\s*([\d.]+)%\s*STD_ERR:\s*([\d.]+)%\s*Observed:\s*Good:\s*(\d+)\s*Acceptable:\s*(\d+)\s*Warning:\s*(\d+)\s*Critical:\s*(\d+)\s*Crashes:\s*(\d+)', data)
    
    print(f"Found {len(targets)} targets.")  # Debugging step to check the number of targets found
    
    # If no targets found, return an empty DataFrame
    if not targets:
        print("No targets found in the input data.")
        return pd.DataFrame()

    # Create lists to hold extracted data
    layers = []
    masked = []
    observed_good = []
    observed_acceptable = []
    observed_warning = []
    observed_critical = []
    observed_crashes = []
    total_injections = []
    total_observed = []
    relative_masked = []
    relative_good = []
    relative_acceptable = []
    relative_warning = []
    relative_critical = []
    relative_crashes = []
    #recalculated_accuracy = []
    
    # Loop through each target to process data
    for target in targets:
        layer = f"Layer {int(target[0]) + 1}"  # Layer starts at Layer 1, so add 1 to index
        masked_value = int(target[1])
        mfr = float(target[2])
        std_err = float(target[3])
        
        good = int(target[4])
        acceptable = int(target[5])
        warning = int(target[6])
        critical = int(target[7])
        crashes = int(target[8])
        
        # Calculate the total number of observations
        total_observed_value = good + acceptable + warning + critical + crashes
        
        # Calculate relative values based on masked + observed
        total_injection_value = masked_value + total_observed_value
        relative_masked_value = masked_value / total_injection_value if total_injection_value else 0
        relative_good_value = good / total_injection_value if total_observed_value else 0
        relative_acceptable_value = acceptable / total_injection_value if total_observed_value else 0
        relative_warning_value = warning / total_injection_value if total_observed_value else 0
        relative_critical_value = critical / total_injection_value if total_observed_value else 0
        relative_crashes_value = crashes / total_injection_value if total_observed_value else 0
        
        # Recalculate accuracy: (Good + Acceptable + Warning + Critical) / Total Predictions
        
        #total_predictions += total_injection_value - crashes
        #recalculated_accuracy_value = (good + acceptable + warning + critical) / total_predictions * 100 if total_predictions else 0

        # Append all values to the respective lists
        #layers.append(layer)
        masked.append(masked_value)
        observed_good.append(good)
        observed_acceptable.append(acceptable)
        observed_warning.append(warning)
        observed_critical.append(critical)
        observed_crashes.append(crashes)
        total_injections.append(total_injection_value)
        total_observed.append(total_observed_value)
        relative_masked.append(relative_masked_value)
        relative_good.append(relative_good_value)
        relative_acceptable.append(relative_acceptable_value)
        relative_warning.append(relative_warning_value)
        relative_critical.append(relative_critical_value)
        relative_crashes.append(relative_crashes_value)
        #recalculated_accuracy.append(recalculated_accuracy_value)

    # Check if lists have any data
    #print(f"Processed {len(layers)} layers.")  # Debugging step to check if data is being processed correctly

    

    
    # Create a DataFrame to organize the data in a nice table
    df = pd.DataFrame({
        #'Layer': layers,
        'Masked': masked,
        'Observed Good': observed_good,
        'Observed Acceptable': observed_acceptable,
        'Observed Warning': observed_warning,
        'Observed Critical': observed_critical,
        'Observed Crashes': observed_crashes,
        'Total Injections': total_injections,
        'Total Observed': total_observed,
        'Relative Masked': [f"{x*100:.2f}%" for x in relative_masked],
        'Relative Good': [f"{x*100:.2f}%" for x in relative_good],
        'Relative Acceptable': [f"{x*100:.2f}%" for x in relative_acceptable],
        'Relative Warning': [f"{x*100:.2f}%" for x in relative_warning],
        'Relative Critical': [f"{x*100:.2f}%" for x in relative_critical],
        'Relative Crashes': [f"{x*100:.2f}%" for x in relative_crashes],
        #'Accuracy (%)': recalculated_accuracy
    })

    return df


def extract_classifications(data):
    # Regular expression to match the numbers in the first line
    match = re.search(r'Correct Classifications:\s*(\d+)\s*\(Golden:\s*(\d+)\)', data)
    match2=re.search(r'Total Predictions:\s*(\d+)',data)
    
    if match:
        correct_classifications = int(match.group(1))  # First number: Correct Classifications
        golden_classifications = int(match.group(2))  # Second number: Golden
        total_predictions = int(match2.group(1))
        accuracy_fi=correct_classifications/total_predictions
        accuracy_golden=golden_classifications/total_predictions
        difference = accuracy_fi - accuracy_golden
        print(f"Correct Classifications FI: {correct_classifications}")
        print(f"Correct Classifications Golden: {golden_classifications}")
        print(f"Accuracy FI: {accuracy_fi*100:.2f}%") 
        print(f"Accuracy Golden: {accuracy_golden*100:.2f}%")  
        print(f"Difference: {difference*100:.2f}%") 
        return correct_classifications, golden_classifications, total_predictions
    else:
        print("No match found.")
        return None, None
