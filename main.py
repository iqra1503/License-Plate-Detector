

import cv2
import numpy as np
from ultralytics import YOLO
from sort.sort import *
#from google.colab.patches import cv2_imshow
from util import get_car, read_license_plate,write_csv

results = {}


mot_tracker = Sort()
# ... rest of your code

#load models
coco_model = YOLO('yolov8n.pt')  #detect cars
license_plate_detector = YOLO('/content/license_plate_detector.pt')

#load video
cap = cv2.VideoCapture('/content/sample.mp4')
vehicles = [2,3,5,7]

#read frames
frame_num = -1
ret = True
while ret:
  frame_num += 1
  ret, frame=cap.read()
  if ret:
    

    results[frame_num] = {}

    #detect vehicles
    detections = coco_model(frame)[0]
    detections_= [] #all bounding boxes f vehicles thst going to be detected
    for detection in detections.boxes.data.tolist():
      x1,y1,x2,y2,score,class_id = detection
      if int(class_id) in vehicles:
        detections_.append( [x1,y1,x2,y2,score]) #not taking the class_id as they r only used to identify the type of the vehicles.
      #from now onwards, 'detections_' is the new variable which we only care about, for further coding

    #track vehicles
    track_id = mot_tracker.update(np.asarray(detections_))

    #detect License plate
    license_plates = license_plate_detector(frame)[0]
    for license_plate in license_plates.boxes.data.tolist():
      x1,y1,x2,y2,score,class_id = license_plate


      #assign license plates to cars
      xcar1,ycar1,xcar2,ycar2,car_id = get_car (license_plate,track_id)

      if car_id != -1:
        #crop license plate
        license_plate_crop = frame[int(y1):int(y2),int(x1):int(x2), :]

        #process license plate
        license_plate_crop_gray = cv2.cvtColor(license_plate_crop,cv2.COLOR_BGR2GRAY)
        _,license_plate_crop_thresh = cv2.threshold(license_plate_crop_gray,64,255,cv2.THRESH_BINARY_INV)#lower than 64->takes to 255...higher than 64 -> takes to 0

      #from google.colab.patches import cv2_imshow
      #cv2_imshow(license_plate_crop)
      #cv2_imshow(license_plate_crop_thresh)

      #read license plate
      license_plate_text, license_plate_text_score = read_license_plate(license_plate_crop_thresh)

      if license_plate_text is not None:
        results[frame_num][car_id] = {'car': {'bbox':[xcar1,ycar1,xcar2,ycar2]} ,
                                      'license_plate':{'bbox':[x1,y1,x2,y2],
                                                       'text': license_plate_text,
                                                       'bbox_score': score,
                                                       'text_score': license_plate_text_score}}






#write results
write_csv(results, './test.csv')




