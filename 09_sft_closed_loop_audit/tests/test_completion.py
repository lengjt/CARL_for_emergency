import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from audit.metrics import classify_completion, first_time,command_elapsed_time

RULES=json.loads((Path(__file__).resolve().parents[1]/'config/protocol.json').read_text())['completion']


def test_post_pass_failure_invalidates_whole_rollout_success():
    times=np.arange(0,3,.1);speeds=np.ones(len(times))*10
    assert classify_completion(times,speeds,80,60,70,True,RULES)[0]=='completed_pass'
    assert classify_completion(times,speeds,80,60,70,False,RULES)[0]=='incomplete'


def test_transient_stop_or_stop_after_obstacle_is_not_safe_stop():
    times=np.arange(0,3,.1);speeds=np.zeros(len(times))
    assert classify_completion(times,speeds,40,60,70,True,RULES)[0]=='safe_stop'
    speeds[-5]=1
    assert classify_completion(times,speeds,40,60,70,True,RULES)[0]=='incomplete'
    speeds[:]=0
    assert classify_completion(times,speeds,65,60,70,True,RULES)[0]=='incomplete'


def test_event_at_final_sample_and_absent_event():
    assert first_time(np.array([0,.1,.2]),[False,False,True])==.2
    assert first_time(np.array([0,.1,.2]),[False,False,False]) is None


def test_actuator_request_timestamp_is_not_response_timestamp():
    row={'timestamp_us':1200000,'control_period_s':.1}
    assert abs(command_elapsed_time(row,1000000)-.1)<1e-12
