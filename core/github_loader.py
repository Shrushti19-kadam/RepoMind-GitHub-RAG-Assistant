import base64
import requests


class GitHubLoader:

    def __init__(self, token=None):

        self.token = token

    def get_headers(self):

        headers = {
            "Accept": "application/vnd.github+json"
        }

        if self.token:

            headers["Authorization"] = (
                f"Bearer {self.token}"
            )

        return headers

    def get_file_content(
        self,
        owner,
        repo,
        file_path
    ):

        url = (
            f"https://api.github.com/repos/"
            f"{owner}/{repo}/contents/{file_path}"
        )

        response = requests.get(
            url,
            headers=self.get_headers(),
            timeout=30
        )

        if response.status_code != 200:
            return None

        data = response.json()

        # GitHub returns file content in Base64
        if "content" not in data:
            return None

        try:

            content = base64.b64decode(
                data["content"]
            ).decode("utf-8")

            return content

        except Exception:

            return None