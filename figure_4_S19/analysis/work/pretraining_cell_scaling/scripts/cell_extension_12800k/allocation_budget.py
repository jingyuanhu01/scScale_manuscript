import os, subprocess, datetime, time

def allocation_end_time():
    if not os.environ.get('SLURM_JOB_ID'):
        return None
    try:
        if os.environ.get('SLURM_JOB_END_TIME'):
            return float(os.environ['SLURM_JOB_END_TIME'])
        result = subprocess.check_output(['scontrol', 'show', 'job', '-o', os.environ['SLURM_JOB_ID']], universal_newlines=True, timeout=10)
        value = next(x.split('=', 1)[1] for x in result.split() if x.startswith('EndTime='))
        return datetime.datetime.strptime(value, '%Y-%m-%dT%H:%M:%S').timestamp()
    except (ValueError, StopIteration, OSError, subprocess.SubprocessError):
        return None

def deadline_near(end, now=None, reserve=180):
    return end is not None and (time.time() if now is None else now) >= end - reserve

def stop_after_checkpoint(end, processed, maximum, now=None):
    return end is None or processed >= maximum or deadline_near(end, now)
