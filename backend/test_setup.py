import os
from dotenv import load_dotenv
from supabase import create_client
from adaption import Adaption

load_dotenv()

# 1. Test Supabase
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
res = sb.table("documents").select("id").limit(1).execute()
print("Supabase connected! Documents found:", len(res.data))

# 2. Test Adaption & list available models
ai = Adaption()  # reads ADAPTION_API_KEY automatically
models = ai.models.list()
print("Adaption connected! Available models:")
for m in models.data:
    print(" -", m.id)