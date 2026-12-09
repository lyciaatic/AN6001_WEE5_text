import joblib
import gradio as gr

# Load the files from the local directory where they were saved
model = joblib.load("model.pkl")
cv = joblib.load("cv.pkl")

def predict (headline):
  q = cv.transform([headline])
  pred = model.predict(q)[0]
  return pred
 
iface = gr.Interface(fn=predict, inputs="text", outputs="text")
iface.launch(sever_name="0.0.0.0")
