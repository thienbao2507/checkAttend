import os
import logging

APP_ENV = os.getenv("APP_ENV", "dev").lower()

class BaseConfig:
    DEBUG = False
    LOG_LEVEL = logging.INFO

class DevConfig(BaseConfig):
    DEBUG = True
    LOG_LEVEL = logging.DEBUG

class TestConfig(BaseConfig):
    DEBUG = False
    LOG_LEVEL = logging.INFO

class StageConfig(BaseConfig):
    DEBUG = False
    LOG_LEVEL = logging.INFO

class ProdConfig(BaseConfig):
    DEBUG = False
    LOG_LEVEL = logging.WARNING

def get_config():
    if APP_ENV == "prod":
        return ProdConfig()
    if APP_ENV == "stage":
        return StageConfig()
    if APP_ENV == "test":
        return TestConfig()
    return DevConfig()
