import numpy as np
#photo editing app  creating arrays representing pixels intensity
# Create a 2D array representing a grayscale (0 - 255)
grayscale_image = np.array([[100, 120, 130],
                             [80, 90, 110],
                             [150, 160, 170]])
#increase brightness by 20 to all pixels
brightened_image = np.clip(grayscale_image + 20, 0, 255)
print("increased Brighteness Image: ", brightened_image)

#average brightness of the image
average_brightness = np.mean(brightened_image)
print("Average Brightness: ", average_brightness)
 
#extract a 2x2 subarray from the top left corner
extracted_region = brightened_image[0:2, 0:2]
print("Extracted Region from top left coner: ", extracted_region)

