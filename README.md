### Task Execution Commands

#### Single-Task

- **Flow Task**:

  ```bash
  bash
   
  python main02.py --config ./config/d05.conf
  ```

- **Speed Task**:

  ```bash
  bash
   
  python main02.py --config ./config/d05.conf
  ```

#### Multi-Task (Flow + Speed)

```bash
bash
 
python main_multitask.py --config_file config/d05_multitask.conf --multi_task
```

### Dataset Address

**Dataset Address**: The node data of the dataset has already been provided. Upon acceptance of the paper, all data will be made available.

------

**Explanation**:

- The above commands are used to execute the training/testing processes for single-task (flow or speed) and multi-task (flow + speed) scenarios.
- For single-task execution, the same configuration file `d05.conf` is used, but the flow or speed task is executed separately based on actual requirements (Note: The two single-task commands are identical in the original description, and adjustments to the configuration file or parameters may be necessary according to actual needs).
- For multi-task execution, a dedicated configuration file `d05_multitask.conf` is used, and the `--multi_task` parameter is specified to enable multi-task mode.
- The dataset address section should be supplemented with actual information as needed.
