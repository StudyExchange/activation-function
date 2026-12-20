import multiprocessing
import time


def producer(queue, producer_id, tasks, counter):
    for task in tasks:
        while True:
            with counter.get_lock():
                if counter.value % 3 == producer_id:
                    data = f"Producer {producer_id} - Task {task}"
                    queue.put(data)
                    print(f"Producer {producer_id} produced: {data}")
                    counter.value += 1
                    break


def consumer(queue):
    while True:
        data = queue.get()
        if data == "STOP":
            break
        print(f"Consumer consumed: {data}")
        time.sleep(2)


if __name__ == "__main__":
    tasks = [1, 2, 3, 4, 5]  # 任务列表
    counter = multiprocessing.Value("i", 0)  # 共享的计数器

    queue = multiprocessing.Queue(maxsize=3)  # 设置队列最大长度为3

    # 创建一个消费者进程
    consumer_process = multiprocessing.Process(target=consumer, args=(queue,))
    consumer_process.start()

    # 创建多个生产者进程
    producer_processes = []
    for i in range(3):
        producer_process = multiprocessing.Process(target=producer, args=(queue, i, tasks, counter))
        producer_processes.append(producer_process)
        producer_process.start()

    # 等待所有生产者进程结束
    for producer_process in producer_processes:
        producer_process.join()

    # 向队列中放入停止信号，通知消费者进程结束
    queue.put("STOP")

    # 等待消费者进程结束
    consumer_process.join()
