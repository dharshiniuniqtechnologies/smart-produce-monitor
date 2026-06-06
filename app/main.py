import requests

class CloudVisionClient:
    def __init__(self):
        # 1. Grab your raw public URL from your Colab notebook output logs
        # 🚨 IMPORTANT: Make sure there is NO "/analyze" or trailing slashes at the end of this base string!
        base_url = "https://contact-overprice-stammer.ngrok-free.dev" 
        
        # 2. This formats the endpoint cleanly to prevent slash and routing mismatches
        self.endpoint = f"{base_url.rstrip('/')}/analyze"

    def process_image(self, image_bytes: bytes, target_fruit: str) -> dict:
        """
        Transfers image bytes and a dynamic fruit prompt target to the cloud backend.
        """
        try:
            # Package the image binary data matching FastAPI's UploadFile expectations
            files = {"file": ("image.jpg", image_bytes, "image/jpeg")}
            
            # Package the dynamic text string selection matching FastAPI's Form parameters
            data = {"fruit": target_fruit} 
            
            # Dispatch the combined network request payload
            response = requests.post(self.endpoint, files=files, data=data, timeout=45)
            
            # Handle standard routing codes cleanly
            if response.status_code == 200:
                return response.json()
            else:
                return {
                    "status": "error",
                    "message": f"Cloud rejected request with status code: {response.status_code}. Verify your endpoint string route."
                }
        except requests.exceptions.RequestException as e:
            return {
                "status": "error",
                "message": f"Failed to reach the SAM 3 Cloud Backend: {str(e)}"
            }