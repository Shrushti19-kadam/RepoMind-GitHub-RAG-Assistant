from pathlib import Path


# Completely ignore these folders
IGNORED_DIRECTORIES = {
    ".git",
    ".github",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    ".idea",
    ".vscode",
}


# Files useful for our RAG system
ALLOWED_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".go",
    ".rs",
    ".php",
    ".rb",
    ".swift",
    ".kt",
    ".html",
    ".css",
    ".scss",
    ".md",
    ".json",
    ".yaml",
    ".yml",
    ".txt",
}


def should_include_file(file_path):

    path = Path(file_path)

    # Check ignored folders
    for part in path.parts:

        if part in IGNORED_DIRECTORIES:
            return False

    # Check file extension
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return False

    return True