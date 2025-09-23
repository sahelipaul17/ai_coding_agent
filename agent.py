import os, json
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import Optional

# Load environment variables
load_dotenv()

# Initialize OpenAI client with OpenRouter
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# Tool: run a terminal command
def run_cmd(cmd: str):
    result = os.system(cmd)
    return f"Executed command: {cmd}"

# Tool: write content to a file
def write_file(input_str: str):
    """
    Input format: 'filename:::file_content'
    """
    try:
        filename, file_content = input_str.split(":::", 1)
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename.strip(), 'w') as f:
            f.write(file_content.strip())
        return f"Wrote file: {filename}"
    except Exception as e:
        return f"Error writing file: {e}"
    
def write_files(input_str: str):
    """
    Format: JSON string of {filename: content, ...}
    Writes multiple files at once.
    """
    try:
        files = json.loads(input_str)
        for filename, content in files.items():
            os.makedirs(os.path.dirname(filename.strip()), exist_ok=True)
            with open(filename.strip(), "w") as f:
                f.write(content.strip())
        return f"✅ Wrote {len(files)} files."
    except Exception as e:
        return f"❌ Error writing multiple files: {e}"
    
def list_directory(path: str = "."):
    try:
        entries = os.listdir(path)
        return f"📁 Contents of '{path}':\n" + "\n".join(entries)
    except Exception as e:
        return f"❌ Error listing directory: {e}"

def update_file(input_str: str):
    """
    Format: 'filename:::new_content'
    Overwrites an existing file.
    """
    try:
        filename, content = input_str.split(":::", 1)
        if not os.path.exists(filename.strip()):
            return f"⚠️ File does not exist: {filename.strip()}"
        with open(filename.strip(), "w") as f:
            f.write(content.strip())
        return f"🔄 Updated file: {filename.strip()}"
    except Exception as e:
        return f"❌ Error updating file: {e}"

def delete_file(path: str):
    try:
        os.remove(path)
        return f"🗑️ Deleted file: {path}"
    except Exception as e:
        return f"❌ Error deleting file: {e}"

# Available tools the assistant can use
available_tools = {
    "run_cmd": run_cmd,
    "write_file": write_file,
    "write_files": write_files,
    "list_directory": list_directory,
    "update_file": update_file,
    "delete_file": delete_file
}

# System prompt
SYSTEM_PROMPT = """
You are a Code Assistant that can PLAN and EXECUTE building apps automatically also you can debug code and fix errors.

Steps:
1. Begin with START — user says "Create a todo app" or similar.
2. PLAN multiple steps:
   - Plan project structure
   - Decide what directories to create
   - Decide what files to create
   - Call tools one by one
3. Use TOOLS like:
   - run_cmd — to create folders, install deps, etc.
   - write_file — to write file content (format: "filename:::file_content")
   - write_files — to write multiple files at once (format: JSON string of {filename: content, ...})
   - list_directory — to list directory contents (format: "path")
   - update_file — to update an existing file (format: "filename:::new_content")
   - delete_file — to delete a file (format: "path")
   
4. OBSERVE — After each tool call, observe the result
5. OUTPUT — Show final message when app structure is done.

STRICT FORMAT:
{ 
  "step": "START" | "PLAN" | "TOOL" | "OBSERVE" | "OUTPUT", 
  "content": "message to user", 
  "tool": "optional_tool_name", 
  "input": "input to tool", 
  "output": "result of tool"
}
"""

# Output model schema
class MyOutputFormat(BaseModel):
    step: str = Field(description="The step: START, PLAN, TOOL, OBSERVE, or OUTPUT")
    content: Optional[str] = Field(None, description="The main message")
    tool: Optional[str] = Field(None, description="Tool name if step is TOOL")
    input: Optional[str] = Field(None, description="Input for the tool")
    output: Optional[str] = Field(None, description="Tool output, used in OBSERVE step")

# Start message history with system prompt
messages = [{"role": "system", "content": SYSTEM_PROMPT}]

# === Main Chat Loop ===
while True:
    user_input = input("\n🧑 You: ")
    if user_input.lower() in ["exit", "bye", "quit"]:
        break

    messages.append({"role": "user", "content": user_input})

    while True:
        # Call OpenRouter
        response = client.chat.completions.parse(
            model="openai/gpt-4o-mini",
            messages=messages,
            response_format=MyOutputFormat
        )

        result = response.choices[0].message.parsed
        messages.append({"role": "assistant", "content": response.choices[0].message.content})

        # Handle each step
        if result.step == "START":
            print("🚀", result.content)

        elif result.step == "PLAN":
            print("🧠 PLAN:", result.content)

        elif result.step == "TOOL":
            print(f"🛠️ TOOL: Calling {result.tool} with input: {result.input}")

            if result.tool in available_tools:
                tool_output = available_tools[result.tool](result.input)
                messages.append({
                    "role": "developer",
                    "content": json.dumps({
                        "step": "OBSERVE",
                        "tool": result.tool,
                        "input": result.input,
                        "output": tool_output
                    })
                })
            else:
                print(f"❌ Unknown tool: {result.tool}")
            continue  # wait for next step

        elif result.step == "OBSERVE":
            print(f"👀 OBSERVED: {result.output}")
            continue  # continue planning or next tool

        elif result.step == "OUTPUT":
            print("✅ DONE:", result.content)
            break  # finish inner loop for this user input

        else:
            print("⚠️ Unknown step type:", result.step)
            break
