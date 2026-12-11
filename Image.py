import os
import cv2
import requests
import numpy as np
import hashlib

from ddgs import DDGS

# -------------------------------
# SETTINGS
# -------------------------------

TARGET_COUNT = 10
OUTPUT_FOLDER = "Nani_Faces"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# OpenCV Face Detector
detector_path = (
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(detector_path)

if face_detector.empty():
    raise RuntimeError("Face detector could not be loaded!")

print("OpenCV Ready:", cv2.__version__)

# -------------------------------
# IMAGE SEARCH
# -------------------------------

queries = [
    "Nani Telugu actor face portrait",
    "Actor Nani close up face",
    "Natural Star Nani headshot portrait HD",
    "Nani smiling face portrait",
    "Nani HD face photos",
    "Nani latest portrait photos 2026",
    "Nani clean face close up",
    "Nani movie still face portrait",
    "Nani Dasara movie close up face",
    "Nani Hi Nanna face portrait",
    "Nani Jersey movie face close up",
    "Nani Shyam Singha Roy portrait",
    "Nani beard look face portrait",
    "Nani handsome face HD wallpaper",
    "Nani professional photoshoot headshot",
    "Nani front face close up portrait",
    "Nani natural expression face photo",
    "Nani smiling headshot HD",
    "Young Nani face portrait",
    "Nani recent event close up photos"
]

image_urls = []

try:
    with DDGS() as ddgs:

        for query in queries:

            if len(image_urls) >= 300:
                break

            print("\nSearching:", query)

            results = ddgs.images(
                query,
                max_results=100
            )

            for result in results:

                url = result.get("image")

                if url and url not in image_urls:
                    image_urls.append(url)

    print("\nTotal image URLs:", len(image_urls))

except Exception as e:
    print("Search error:", e)

# -------------------------------
# DOWNLOAD AND FACE CROP
# -------------------------------

session = requests.Session()

session.headers.update({
    "User-Agent": "Mozilla/5.0"
})

count = 0
processed_hashes = set()

for index, url in enumerate(image_urls):

    if count >= TARGET_COUNT:
        break

    try:

        response = session.get(
            url,
            timeout=15
        )

        response.raise_for_status()

        # Avoid extremely large downloads
        if len(response.content) > 15 * 1024 * 1024:
            continue

        # Convert downloaded bytes to image
        img_array = np.frombuffer(
            response.content,
            dtype=np.uint8
        )

        img = cv2.imdecode(
            img_array,
            cv2.IMREAD_COLOR
        )

        if img is None:
            continue

        # Duplicate image check
        image_hash = hashlib.md5(
            response.content
        ).hexdigest()

        if image_hash in processed_hashes:
            continue

        processed_hashes.add(image_hash)

        # Convert to grayscale
        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        # Detect faces
        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(80, 80)
        )

        if len(faces) == 0:
            continue

        # Select largest detected face
        x, y, w, h = max(
            faces,
            key=lambda face: face[2] * face[3]
        )

        # Square crop with margin
        center_x = x + w // 2
        center_y = y + h // 2

        side = int(max(w, h) * 1.35)

        x1 = max(0, center_x - side // 2)
        y1 = max(0, center_y - side // 2)

        x2 = min(img.shape[1], x1 + side)
        y2 = min(img.shape[0], y1 + side)

        # Adjust crop to square
        crop = img[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        # Resize face
        crop = cv2.resize(
            crop,
            (224, 224),
            interpolation=cv2.INTER_AREA
        )

        # Save image
        count += 1

        filename = os.path.join(
            OUTPUT_FOLDER,
            f"Nani_{count:03d}.jpg"
        )

        success = cv2.imwrite(filename, crop)

        if success:
            print(
                f"Saved {count}/{TARGET_COUNT}: {filename}"
            )
        else:
            count -= 1

    except requests.RequestException as e:
        print("Download skipped:", str(e)[:100])

    except Exception as e:
        print("Image processing skipped:", str(e)[:100])

# -------------------------------
# FINAL REPORT
# -------------------------------

session.close()

print("\n-----------------------------")
print("PROCESS COMPLETED")
print("-----------------------------")

print("Total face images:", count)
print("Target:", TARGET_COUNT)
print("Output folder:", os.path.abspath(OUTPUT_FOLDER))

if count == TARGET_COUNT:
    print("Successfully collected 100 face crops!")
else:
    print("100 faces not available.")
    print("Try running the program again later.")


from PIL import Image
import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

path = r"C:\Users\Administrator\Pictures\Images ML"
dir = ['sharukh_Faces', 'Prabas_Faces', 'Nanii_Faces']

new_li = []
name_li = []

for d in dir:
    for img in os.listdir(os.path.join(path, d)):
        name_li.append(d[0:5])
        img_open = Image.open(os.path.join(path, d, img)).convert('RGB')
        # print(img_open)
        img_resized = img_open.resize((224, 224))
        img_arr = np.array(img_resized).reshape(-1)
        new_li.append(img_arr)

df = pd.DataFrame(new_li)
df["target"] = name_li

df.to_csv(r"C:\Users\Administrator\Pictures\Images ML\ImageData.csv")



df = pd.read_csv(r"C:\Users\Administrator\Pictures\Images ML\ImageData.csv")
df1 = df.drop(columns=["target" , "Unnamed: 0"])
img = df1.loc[0].tolist()
img = np.array(img , dtype = np.uint8)
print(img)
img_reshape = img.reshape(224 ,224 , 3)
final_img = Image.fromarray(img_reshape)
final_img.show()



from sklearn.linear_model import LogisticRegression
model =  LogisticRegression(
    C=1.0,
    max_iter=1000,
    solver='lbfgs'
)                    #------------> ATTRIBUTES

df=pd.read_csv(r"C:\Users\Administrator\Pictures\Images ML\ImageData.csv")
# df1=df.drop(columns=["Unnamed:0"])
X = df.drop(columns=["target", "Unnamed: 0"], errors="ignore")

img_list_conv=[]
for x in range(X.shape[0]):
    img=X.loc[x].tolist()
    img_arr=np.array(img,dtype=np.uint8)
    img_list_conv.append(img_arr)

img_list_conv=np.array(img_list_conv)
img_list_conv = img_list_conv.reshape(img_list_conv.shape[0], -1)

Y=df["target"]

X_train,X_test,y_train,y_test=train_test_split(img_list_conv,Y,test_size=0.2,random_state=0)



model.fit(X_train, y_train)
def PredictedImage(img_url):
    img_open=Image.open(img_url).convert('RGB')
    img_resized=img_open.resize((224,224))
    img_arr=np.array(img_resized,dtype=np.uint8)
    # print(img_arr)
    img_arr = img_arr.flatten()
    img_arr = img_arr.reshape(1, -1)
    # model.fit(X_train, y_train)
    res = model.predict(img_arr)
    print("Predicted Actor:" ,res)


PredictedImage(r"C:\Users\Administrator\Pictures\Images ML\Nanii_Faces\Nani_005.jpg")
