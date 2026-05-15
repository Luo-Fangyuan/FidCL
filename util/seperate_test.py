from base.graph_recommender import GraphRecommender
from base.recommender import Recommender
from data.loader import FileIO
from collections import defaultdict


def generate_set(test_path):
    test_set = defaultdict(dict)
    test_data = FileIO.load_data_set(test_path, 'graph')
    for user, item, rating in test_data:
        # if user in self.user and item in self.item:
        test_set[user][item] = rating
    return test_set
        # test_set_item.add(item)

def test(test_path):
    def process_bar(num, total):
        rate = float(num) / total
        ratenum = int(50 * rate)
        print(f'\rProgress: [{"+" * ratenum}{" " * (50 - ratenum)}]{ratenum * 2}%', end='', flush=True)

    rec_list = {}
    test_set = generate_set(test_path)
    user_count = len(test_set)
    for i, user in enumerate(test_set):
        candidates = predict(user)
        rated_list, _ = self.data.user_rated(user)
        for item in rated_list:
            candidates[self.data.item[item]] = -10e8
        ids, scores = find_k_largest(self.max_N, candidates)
        item_names = [self.data.id2item[iid] for iid in ids]
        rec_list[user] = list(zip(item_names, scores))
    #     if i % 1000 == 0:
    #         process_bar(i, user_count)
    # process_bar(user_count, user_count)
    print('')
    return rec_list


def fast_evaluation(epoch):
    print('Evaluating the model...')

    rec_list = test(test_path)
    measure = ranking_evaluation(self.data.test_set, rec_list, [self.max_N])

    performance = {k: float(v) for m in measure[1:] for k, v in [m.strip().split(':')]}

    if self.bestPerformance:
        count = sum(1 if self.bestPerformance[1][k] > performance[k] else -1 for k in performance)
        if count < 0:
            self.bestPerformance = [epoch + 1, performance]
            self.save()
    else:
        self.bestPerformance = [epoch + 1, performance]
        self.save()

    print('-' * 80)
    print(f'Real-Time Ranking Performance (Top-{self.max_N} Item Recommendation)')
    measure_str = ', '.join([f'{k}: {v}' for k, v in performance.items()])
    print(f'*Current Performance*\nEpoch: {epoch + 1}, {measure_str}')
    bp = ', '.join([f'{k}: {v}' for k, v in self.bestPerformance[1].items()])
    print(f'*Best Performance*\nEpoch: {self.bestPerformance[0]}, {bp}')
    print('-' * 80)
    return measure