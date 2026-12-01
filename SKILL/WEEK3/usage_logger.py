import os
import time
from datetime import datetime, timezone

from pymongo import MongoClient
from pymongo.errors import PyMongoError


class UsageLogger:
    """Persists LLM call metrics and errors to MongoDB."""

    def __init__(self, db_name="llm_monitoring", collection_name="api_usage"):
        mongo_uri = os.getenv("MONGODB_URI")
        if not mongo_uri:
            raise ValueError("MONGODB_URI not found in .env")

        self.client = MongoClient(
            mongo_uri,
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=5000,
            socketTimeoutMS=10000,
            retryWrites=True,
        )

        # Verify that MongoDB is reachable at startup
        self.client.admin.command("ping")

        db = self.client[db_name]
        self.collection = db[collection_name]

    def log_call(self, record):
        record["timestamp"] = datetime.now(timezone.utc)

        for attempt in range(3):
            try:
                self.collection.insert_one(record)
                print("Usage details saved to MongoDB.")
                return True
            except PyMongoError as error:
                print(f"MongoDB write attempt {attempt + 1} failed: {error}")
                if attempt < 2:
                    time.sleep(2 ** attempt)

        print("Warning: usage record could not be saved.")
        return False

    def close(self):
        self.client.close()
