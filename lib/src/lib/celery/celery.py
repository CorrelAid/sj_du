import os
import subprocess
from celery import Celery
import sys
from dotenv import load_dotenv

load_dotenv()


REDIS_URL = os.getenv("REDIS_URL")

LLM_API_CONCURRENCY = os.getenv("LLM_API_CONCURRENCY")

if not REDIS_URL:
    sys.exit("Error: REDIS_URL environment variable is not set.")

app_name = "lib.celery"

app = Celery(
    app_name,
    broker=REDIS_URL,
    backend="rpc://",
    include=["lib.celery.queues"],
)

app.conf.update(
    task_acks_late=True,  # Only acknowledge tasks after they're completed
    task_time_limit=600,  # Set appropriate time limits
    broker_pool_limit=None,  # No limit on broker connections
    worker_max_tasks_per_child=1000  # Restart workers periodically to prevent memory leaks
)


def start_worker(queue_name, concurrency):
    """
    Start a Celery worker for a specific queue with a given concurrency level.

    Args:
        queue_name (str): The name of the queue the worker will consume from.
        concurrency (int): The number of worker processes for this worker.
    """
    command = [
        "celery",
        "-A",
        app_name,
        "worker",
        "--queues",
        queue_name,
        "--loglevel",
        "info",
        "-P",
    "gevent",
        "--concurrency",
        str(concurrency),  # Make sure this is converted to string
        "--without-gossip",
        "--without-mingle",
        "--without-heartbeat",
        "--prefetch-multiplier=1"
    ]

    print(f"Starting worker for queue: {queue_name} with concurrency: {concurrency}")
    return subprocess.Popen(command)


def start_celery():
    """
    Start multiple Celery workers for different queues and manage their lifecycle.
    With immediate termination on interrupt or exit.
    """
    import signal
    import sys

    workers = [
        {"queue": "queue_llm_api", "concurrency": LLM_API_CONCURRENCY},
        {"queue": "queue_low_priority", "concurrency": 2},
    ]

    # Start each worker and keep track of processes
    worker_processes = []
    for worker in workers:
        process = start_worker(worker["queue"], worker["concurrency"])
        worker_processes.append(process)

    def kill_workers(signum=None, frame=None):
        print("Immediately killing all worker processes...")
        for process in worker_processes:
            try:
                process.kill()  # Use kill() instead of terminate() for immediate termination
            except Exception as e:
                print(f"Error killing process: {e}")
        print("All workers killed.")
        sys.exit(0)

    # Register signal handlers
    signal.signal(signal.SIGINT, kill_workers)   # Ctrl+C
    signal.signal(signal.SIGTERM, kill_workers)  # kill command

    try:
        for process in worker_processes:
            process.wait()
    except Exception as e:
        print(f"Error in worker management: {e}")
        kill_workers()

    return worker_processes
