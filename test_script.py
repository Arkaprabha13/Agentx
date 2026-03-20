import json
import urllib.request
import urllib.error
from dotenv import dotenv_values

def run_diagnostics():
    print("\n" + "="*50)
    print("🔍 LANGSMITH CONNECTION DIAGNOSTICS")
    print("="*50)

    # 1. Read directly from the .env file (Bypasses Windows Terminal Cache)
    print("\n[1] Reading raw .env file...")
    env_vars = dotenv_values("agentx/.env")
    
    endpoint = env_vars.get("LANGSMITH_ENDPOINT", "Not Found").strip()
    project = env_vars.get("LANGCHAIN_PROJECT", "Not Found").strip()
    tenant = env_vars.get("LANGCHAIN_TENANT_ID", "None").strip()
    api_key = env_vars.get("LANGCHAIN_API_KEY", "").strip()

    masked_key = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else "MISSING or INVALID"

    print(f"  -> ENDPOINT: {endpoint}")
    print(f"  -> PROJECT:  {project}")
    print(f"  -> TENANT:   {tenant}")
    print(f"  -> API KEY:  {masked_key}")

    if not api_key.startswith("ls__"):
        print("\n❌ ERROR: API Key does not look like a valid LangSmith key (should start with 'ls__').")
        return

    # 2. Ping the API
    print("\n[2] Pinging LangSmith API...")
    base_url = endpoint.rstrip("/")
    url = f"{base_url}/projects"
    
    # If a tenant ID is provided, some LangSmith endpoints prefer it in the headers
    headers = {
        "x-api-key": api_key,
        "Accept": "application/json"
    }
    if tenant and tenant != "None":
        headers["x-tenant-id"] = tenant

    req = urllib.request.Request(url, headers=headers, method="GET")

    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            status = response.getcode()
            print(f"  -> HTTP Status: {status} OK")
            
            payload = response.read().decode("utf-8")
            data = json.loads(payload)
            
            # Extract project names
            projects = data if isinstance(data, list) else data.get("projects", data.get("data", []))
            project_names = [p.get("name") for p in projects if isinstance(p, dict)]
            
            print(f"\n[3] Found {len(project_names)} Projects in this Workspace:")
            for name in project_names:
                if name == project:
                    print(f"  ✅ {name} (MATCHES YOUR .ENV!)")
                else:
                    print(f"  -  {name}")
            
            if project not in project_names:
                print(f"\n❌ ERROR: '{project}' is NOT in the list above.")
                print("   The API key is valid, but the project does not exist in THIS workspace.")
            else:
                print(f"\n🚀 SUCCESS: The project exists and is accessible!")

    except urllib.error.HTTPError as e:
        print(f"  -> HTTP Status: {e.code} {e.reason}")
        if e.code == 401:
            print("\n❌ ERROR 401: Unauthorized. Your API key is invalid or revoked.")
        elif e.code == 404:
            print("\n❌ ERROR 404: Not Found. You are likely hitting the WRONG ENDPOINT (EU vs US).")
            print(f"   Currently trying to hit: {url}")
        else:
            print(f"   Details: {e.read().decode('utf-8')}")
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")

if __name__ == "__main__":
    run_diagnostics()