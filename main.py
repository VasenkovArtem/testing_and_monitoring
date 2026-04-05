'''
Uvicorn entrypoint.

Keep this file small so the service logic lives in the `ml_service` package.
'''

from ml_service.app import app  # noqa: F401



if __name__ == '__main__':
    import uvicorn

    uvicorn.run('ml_service.app:app', host='0.0.0.0', port=8890)