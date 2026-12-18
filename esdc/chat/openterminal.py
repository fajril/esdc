"""OpenTerminal integration for sandboxed code execution.

Provides Shell Executor (run_command) and Code Interpreter (run_python)
tools for data visualization and file operations.
Compatible with Open Terminal v2 (procman) API.
"""

import asyncio
import logging
import uuid
from contextvars import ContextVar
from typing import Annotated, Any
from urllib.parse import quote

import httpx
from langchain.tools import tool

logger = logging.getLogger("esdc.chat.openterminal")

# Tool coroutines use the *owning graph's* config, including during polling
# and uploads. Keep credentials out of model-facing schemas and graph state.
_Settings = tuple[dict[str, Any], dict[str, Any] | None]
_settings: ContextVar[_Settings | None] = ContextVar("ot_settings", default=None)

_DEFAULT_PACKAGES = (
    "matplotlib, seaborn, pandas, numpy, scipy, statsmodels, scikit-learn, plotly"
)


def _configured_tool(template: Any, settings: _Settings, description: str) -> Any:
    async def invoke(*args: Any, **kwargs: Any) -> str:
        token = _settings.set(settings)
        try:
            return await template.coroutine(*args, **kwargs)
        finally:
            _settings.reset(token)

    return template.model_copy(update={"description": description, "coroutine": invoke})


def get_openterminal_tools() -> list[Any] | None:
    """Return OpenTerminal tool instances if configured, else None.

    Called by agent.py during agent creation to conditionally register
    Shell Executor and Code Interpreter tools.
    """
    from esdc.configs import Config

    config = Config.get_openterminal_config()
    if not config:
        logger.info("[OPENTERM] Not configured, tools not registered")
        return None

    ow_config = Config.get_openwebui_config()
    settings = (dict(config), dict(ow_config) if ow_config else None)
    packages = config.get("packages", _DEFAULT_PACKAGES)

    description = (
        "Execute a shell command in a sandboxed Linux environment.\n\n"
        "Use this tool for data visualization, file operations, "
        "and running Python scripts.\n"
        f"The environment has Python with these packages available: {packages}.\n\n"
        "Key guidelines:\n"
        "- For creating plots, use matplotlib/seaborn and save to /home/user/output/\n"
        "- Use timestamped filenames to avoid collisions: "
        "forecast_20260418_143052.png\n"
        "- For multi-step operations, chain commands with &&\n"
        "- If a package is not available, install it first: pip install <package>\n"
        "- Always check the working directory before making changes\n"
        "- Commands run in a sandboxed container — no access to ESDC database\n"
        "- To use data from queries, embed the data directly in the script\n\n"
        "Example workflow for creating a plot:\n"
        "1. Query data using execute_sql\n"
        "2. Construct a Python script with the data embedded\n"
        "3. Run the script via Shell Executor or Code Interpreter\n"
        "4. The plot image will be displayed inline in the chat automatically"
    )

    logger.info(
        "[OPENTERM] Configured | url=%s packages=%s openwebui=%s",
        config["url"],
        packages[:50],
        "yes" if ow_config else "no",
    )
    return [
        _configured_tool(run_command, settings, description),
        _configured_tool(run_python, settings, run_python.description),
    ]


def _get_config() -> dict[str, Any]:
    """Use the graph snapshot, or current config for a direct tool invocation."""
    from esdc.configs import Config

    settings = _settings.get()
    config = settings[0] if settings else Config.get_openterminal_config()
    if not config:
        msg = "OpenTerminal not configured. Add 'openterminal' section to config.yaml."
        raise ValueError(msg)
    return config


def _get_headers() -> dict[str, str]:
    """Build authorization headers from config."""
    config = _get_config()
    headers = {"Content-Type": "application/json"}
    if config.get("api_key"):
        headers["Authorization"] = f"Bearer {config['api_key']}"
    return headers


def _extract_output(result: dict[str, Any]) -> str:
    """Extract output text from v2 API response.

    Open Terminal v2 returns output as a list of entries:
    [{"type": "output", "data": "..."}, ...]

    Args:
        result: Response JSON from /execute endpoint.

    Returns:
        Concatenated output string.
    """
    raw_output = result.get("output", "")
    if isinstance(raw_output, list):
        parts = []
        for entry in raw_output:
            if isinstance(entry, dict) and entry.get("type") == "output":
                parts.append(entry.get("data", ""))
        return "".join(parts).rstrip()
    if isinstance(raw_output, str):
        # v1 format fallback
        return raw_output
    return str(raw_output)


async def _poll_until_done(
    client: httpx.AsyncClient,
    config: dict[str, Any],
    process_id: str,
    max_wait: int,
) -> dict[str, Any]:
    """Poll /execute/{id}/status until command completes or timeout.

    Args:
        client: HTTPX client instance.
        config: OpenTerminal configuration dict.
        process_id: Process ID from /execute response.
        max_wait: Maximum seconds to wait.

    Returns:
        Final status response from API.
    """
    url = f"{config['url']}/execute/{process_id}/status"
    poll_interval = 0.5
    elapsed = 0.0

    while elapsed < max_wait:
        # Use wait param to reduce polling frequency
        params = {"wait": min(poll_interval * 2, 5)}
        try:
            response = await client.get(url, params=params, headers=_get_headers())
            response.raise_for_status()
            result = response.json()

            status = result.get("status", "unknown")
            if status in ("done", "killed", "error"):
                return result

        except httpx.HTTPStatusError as e:
            logger.error(
                "[OPENTERM] poll HTTP_ERROR | status=%d process_id=%s",
                e.response.status_code,
                process_id,
            )
            return {
                "status": "error",
                "exit_code": -1,
                "output": [{"type": "output", "data": f"HTTP error: {e}"}],
            }

        await asyncio.sleep(poll_interval)
        elapsed += poll_interval

    # Timeout: try to kill the process
    logger.warning(
        "[OPENTERM] poll TIMEOUT | process_id=%s elapsed=%.1fs", process_id, elapsed
    )
    try:
        await client.delete(
            f"{config['url']}/execute/{process_id}",
            headers=_get_headers(),
        )
    except Exception as e:
        logger.warning("[OPENTERM] kill process failed: %s", e)

    return {
        "status": "timeout",
        "exit_code": -1,
        "output": [{"type": "output", "data": f"Command timed out after {max_wait}s"}],
    }


@tool("Shell Executor")
async def run_command(
    command: Annotated[
        str,
        (
            "Shell command to execute. Supports chaining (&&, ||, ;), "
            "pipes (|), and redirections."
        ),
    ],
    cwd: Annotated[
        str | None,
        "Working directory for the command. Defaults to /home/user.",
    ] = None,
) -> str:
    """Execute a shell command in a sandboxed Linux environment.

    Use this tool for data visualization, file operations, and running Python scripts.
    The environment has Python available. For creating plots, save to /home/user/.
    """
    config = _get_config()
    timeout = config.get("timeout", 120)
    url = f"{config['url']}/execute"

    payload: dict[str, Any] = {"command": command}
    if cwd:
        payload["cwd"] = cwd

    # v2 API: use wait parameter for synchronous behavior
    # If command finishes within wait period, output is included inline
    params = {"wait": timeout}

    try:
        async with httpx.AsyncClient(timeout=timeout + 30) as client:
            response = await client.post(
                url,
                json=payload,
                params=params,
                headers=_get_headers(),
            )
            response.raise_for_status()
            result = response.json()

            if result.get("status") == "running" and result.get("id"):
                result = await _poll_until_done(client, config, result["id"], timeout)

        exit_code = result.get("exit_code", -1)
        output = _extract_output(result)

        if exit_code != 0:
            logger.warning(
                "[OPENTERM] run_command FAILED | exit_code=%d",
                exit_code,
            )
            return f"Command exited with code {exit_code}.\nOutput:\n{output}"

        logger.info(
            "[OPENTERM] run_command OK | output_len=%d",
            len(output),
        )
        return output

    except httpx.TimeoutException:
        logger.error("[OPENTERM] run_command TIMEOUT")
        return (
            f"Error: Command timed out after {timeout}s. Try simplifying the command."
        )
    except httpx.ConnectError:
        logger.error("[OPENTERM] run_command CONNECT_ERROR | url=%s", url)
        return (
            f"Error: Cannot connect to Shell Executor at {config['url']}. "
            "The service may not be running."
        )
    except httpx.HTTPStatusError as e:
        logger.error(
            "[OPENTERM] run_command HTTP_ERROR | status=%d url=%s",
            e.response.status_code,
            url,
        )
        return (
            f"Error: Shell Executor returned HTTP "
            f"{e.response.status_code}: {e.response.text[:500]}"
        )
    except Exception as e:
        logger.error("[OPENTERM] run_command ERROR | error=%s", e)
        return f"Error: {e}"


@tool("Code Interpreter")
async def run_python(
    code: Annotated[
        str,
        (
            "Python code to execute. Visible in OpenWebUI tool panel. "
            "For visualizations, use the pre-defined `output_image_path` variable. "
            "For database queries, use the pre-defined `DB_PATH` variable "
            "(DuckDB at /home/user/esdc.duckdb). "
            "When this tool returns image markdown, copy it into your final response."
        ),
    ],
) -> str:
    """Execute Python code with automatic script cleanup and image display.

    The code is written to a temporary file, executed, and the file is
    automatically deleted. Pre-defined variables: `output_image_path` for saving
    plots, `DB_PATH` for connecting to the DuckDB database (read-only at
    /home/user/esdc.duckdb).

    Pre-installed libraries: pandas, scikit-learn, seaborn, statsmodels, xgboost,
    duckdb, matplotlib, numpy, scipy, plotly.

    IMPORTANT: When this tool result contains "![Generated Plot](http://...)",
    include that image markdown directly in your final response so the image
    renders inline for the user.

    Example:
        code="import matplotlib.pyplot as plt; plt.plot([1,2,3]); "
             "plt.savefig(output_image_path); print('Done')"
    """
    config = _get_config()

    # Generate UUID for this execution
    img_uuid = str(uuid.uuid4())
    output_path = f"/home/user/img/{img_uuid}.png"

    # Inject pre-defined variables into the code
    db_path = "/home/user/esdc.duckdb"
    injected_code = (
        f'output_image_path = "{output_path}"\nDB_PATH = "{db_path}"\n{code}'
    )

    # Generate UUID for temp script
    script_uuid = str(uuid.uuid4())
    script_path = f"/tmp/script_{script_uuid}.py"

    # Ensure /home/user/img directory exists
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            await client.post(
                f"{config['url']}/execute",
                json={"command": "mkdir -p /home/user/img"},
                params={"wait": 5},
                headers=_get_headers(),
            )
    except Exception:
        pass  # Directory might already exist

    try:
        async with httpx.AsyncClient(timeout=150) as client:
            # Step 1: Write code to temp file
            write_payload = {"path": script_path, "content": injected_code}
            write_response = await client.post(
                f"{config['url']}/files/write",
                json=write_payload,
                headers=_get_headers(),
            )
            write_response.raise_for_status()

            # Step 2: Execute the script
            exec_payload = {"command": f"python {script_path}"}
            exec_params = {"wait": 120}

            exec_response = await client.post(
                f"{config['url']}/execute",
                json=exec_payload,
                params=exec_params,
                headers=_get_headers(),
            )
            exec_response.raise_for_status()
            result_data = exec_response.json()

            # Poll if still running
            status = result_data.get("status", "unknown")
            exit_code = result_data.get("exit_code", -1)

            if status == "running" and result_data.get("id"):
                process_id = result_data["id"]
                poll_result = await _poll_until_done(client, config, process_id, 120)
                status = poll_result.get("status", "unknown")
                exit_code = poll_result.get("exit_code", -1)
                result_data = poll_result

            output = _extract_output(result_data)

            # Step 3: Always delete temp script
            try:
                await client.delete(
                    f"{config['url']}/execute/{result_data.get('id', '')}",
                    headers=_get_headers(),
                )
            except Exception:
                # Try alternative cleanup
                try:
                    await client.post(
                        f"{config['url']}/execute",
                        json={"command": f"rm -f {script_path}"},
                        params={"wait": 5},
                        headers=_get_headers(),
                    )
                except Exception:
                    logger.warning(
                        "[OPENTERM] Failed to cleanup temp script: %s", script_path
                    )

            # Step 4: Check if image was generated and display it
            if output_path in output:
                filename = output_path.split("/")[-1]
                persistent_url = await _upload_image_to_openwebui(output_path, filename)

                if persistent_url:
                    file_url = persistent_url
                else:
                    try:
                        ow_config = _get_ow_config()
                        proxy_url = ow_config.get("proxy_url", ow_config["url"]).rstrip(
                            "/"
                        )
                        server_id = ow_config["terminal_server_id"]
                    except ValueError:
                        proxy_url = config["url"].rstrip("/")
                        server_id = ""

                    encoded_path = quote(output_path, safe="/")
                    if server_id:
                        file_url = (
                            f"{proxy_url}/api/v1/terminals/{server_id}"
                            f"/files/read?path={encoded_path}"
                        )
                    else:
                        file_url = f"{proxy_url}/files/read?path={encoded_path}"

                return (
                    f"Execution complete (exit code: {exit_code}):\n\n"
                    f"```\n{output}\n```\n\n"
                    f"![Generated Plot]({file_url})"
                )

            # Return without image if output_path not found in stdout
            return f"Execution complete (exit code: {exit_code}):\n\n```\n{output}\n```"

    except httpx.TimeoutException:
        logger.error("[OPENTERM] run_python TIMEOUT")
        return "Error: Python execution timed out after 120s."
    except httpx.ConnectError:
        logger.error("[OPENTERM] run_python CONNECT_ERROR")
        return "Error: Cannot connect to Shell Executor."
    except Exception as e:
        logger.error("[OPENTERM] run_python ERROR | %s", e)
        return f"Error: {e}"


def _get_ow_config() -> dict[str, Any]:
    """Resolve OpenWebUI from the same snapshot as the executing terminal."""
    from esdc.configs import Config

    settings = _settings.get()
    config = settings[1] if settings else Config.get_openwebui_config()
    if not config:
        msg = "OpenWebUI not configured. Add 'openwebui' section to config.yaml."
        raise ValueError(msg)
    return config


def _build_file_url(filepath: str, description: str = "") -> str:
    """Build an OpenWebUI proxy URL for a file on the Shell Executor.

    Constructs a URL that routes through OpenWebUI's reverse proxy to
    access files on the Shell Executor sandbox. Uses proxy_url (the
    browser-facing URL) rather than the server-side url.

    Args:
        filepath: Absolute path to the file on the Shell Executor.
        description: Optional alt text for the image.

    Returns:
        Markdown image string: ![description](proxy_url)
    """
    ow_config = _get_ow_config()
    proxy_url = ow_config.get("proxy_url", ow_config["url"]).rstrip("/")
    server_id = ow_config["terminal_server_id"]
    encoded_path = quote(filepath, safe="/")
    file_url = (
        f"{proxy_url}/api/v1/terminals/{server_id}/files/read?path={encoded_path}"
    )
    desc = description or filepath.split("/")[-1]
    return f"![{desc}]({file_url})"


async def _upload_image_to_openwebui(
    image_path: str,
    filename: str,
) -> str | None:
    """Download image from OpenTerminal and upload to OpenWebUI file API.

    Returns persistent file URL, or None on failure so the caller can
    fall back to the terminal proxy URL.
    """
    ot_config = _get_config()
    try:
        ow_config = _get_ow_config()
    except ValueError:
        return None
    api_key = ow_config.get("api_key")
    if not api_key:
        logger.debug("[OPENTERM] No OpenWebUI API key, skipping file upload")
        return None

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            download_resp = await client.get(
                f"{ot_config['url']}/files/read",
                params={"path": image_path},
                headers=_get_headers(),
            )
            download_resp.raise_for_status()
            image_bytes = download_resp.content

            upload_url = ow_config["url"].rstrip("/")
            upload_resp = await client.post(
                f"{upload_url}/api/v1/files/",
                params={"process": "false"},
                files={"file": (filename, image_bytes, "image/png")},
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Accept": "application/json",
                },
            )
            upload_resp.raise_for_status()
            file_data = upload_resp.json()
            file_id = file_data.get("id")
            if not file_id:
                logger.warning("[OPENTERM] OpenWebUI file upload returned no id")
                return None

            proxy_url = ow_config.get("proxy_url", ow_config["url"]).rstrip("/")
            persistent_url = f"{proxy_url}/api/v1/files/{file_id}/content"
            logger.info(
                "[OPENTERM] Image uploaded to OpenWebUI: %s -> %s",
                filename,
                persistent_url,
            )
            return persistent_url

    except Exception as e:
        logger.warning("[OPENTERM] Failed to upload image to OpenWebUI: %s", e)
        return None
