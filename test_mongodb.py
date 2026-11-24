from dotenv import load_dotenv
from pymongo import MongoClient
import os

load_dotenv()

uri = os.getenv("MONGODB_URI")

if not uri:
    raise ValueError("MONGODB_URI is missing from .env")

client = MongoClient(uri, serverSelectionTimeoutMS=10000)

try:
    client.admin.command("ping")
    print("MongoDB Atlas connection successful!")

    db = client["employee_attrition_db"]
    result = db["connection_test"].insert_one({
        "message": "Employee Attrition project connected to Atlas"
    })

    print("Test document inserted:", result.inserted_id)

finally:
    client.close()