import json
import time
import shutil
import os
from collections import defaultdict
import json
from pathlib import Path
import argparse
import random

import tqdm


class COCO:
    def __init__(self, annotation_file=None, origin_img_dir=""):
        """
        Constructor of Microsoft COCO helper class for reading and visualizing annotations.
        :param annotation_file (str): location of annotation file
        :param image_folder (str): location to the folder that hosts images.
        :return:
        """
        # load dataset
        self.origin_dir = origin_img_dir
        self.dataset, self.anns, self.cats, self.imgs = dict(), dict(), dict(), dict()  # imgToAnns　一个图片对应多个注解(mask) 一个类别对应多个图片
        self.imgToAnns, self.catToImgs = defaultdict(list), defaultdict(list)
        if not annotation_file == None:
            print("loading annotations into memory...")
            tic = time.time()
            dataset = json.load(open(annotation_file, "r"))
            assert type(dataset) == dict, "annotation file format {} not supported".format(type(dataset))
            print("Done (t={:0.2f}s)".format(time.time() - tic))
            self.dataset = dataset
            self.createIndex()

    def createIndex(self):
        # create index　　  给图片->注解,类别->图片建立索引
        print("creating index...")
        anns, cats, imgs = {}, {}, {}
        imgToAnns, catToImgs = defaultdict(list), defaultdict(list)
        if "annotations" in self.dataset:
            for ann in self.dataset["annotations"]:
                imgToAnns[ann["image_id"]].append(ann)
                anns[ann["id"]] = ann

        if "images" in self.dataset:
            for img in self.dataset["images"]:
                imgs[img["id"]] = img

        if "categories" in self.dataset:
            for cat in self.dataset["categories"]:
                cats[cat["id"]] = cat

        if "annotations" in self.dataset and "categories" in self.dataset:
            for ann in self.dataset["annotations"]:
                catToImgs[ann["category_id"]].append(ann["image_id"])

        print("index created!")

        # create class members
        self.anns = anns
        self.imgToAnns = imgToAnns
        self.catToImgs = catToImgs
        self.imgs = imgs
        self.cats = cats

    def build(self, tarDir=None, tarFile="./new.json", N=1000):

        load_json = {
            "images": [],
            "annotations": []
        }
        
        for k in self.dataset.keys():
            if k not in ["images", "annotations"]:
                load_json[k] = self.dataset[k]
                
        if not Path(tarDir).exists():
            Path(tarDir).mkdir()
        all_imgids = list(self.imgs.keys())
        random.shuffle(all_imgids)
        
        select_imgids = all_imgids[:N]
        for i in tqdm.tqdm(select_imgids):
            img = self.imgs[i]
            load_json["images"].append(img)
            fname = os.path.join(tarDir, img["file_name"])
            anns = self.imgToAnns[img["id"]]
            for ann in anns:
                load_json["annotations"].append(ann)
            if not os.path.exists(fname):
                shutil.copy(self.origin_dir + "/" + img["file_name"], tarDir)
        
        filedir = os.path.dirname(tarFile)
        os.makedirs(filedir, exist_ok=True)
        with open(tarFile, "w") as f:
            json.dump(load_json, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dsroot", type=str, default=None, help="data root dir")
    # parser.add_argument("--train", type=str, default=None, help="train annotation file")
    # parser.add_argument("--val", type=str, default=None, help="val annotation file")
    parser.add_argument("--out", type=str, default=None, help="output directory")
    parser.add_argument("--div", type=int, default=4, help="division number")
    args = parser.parse_args()
    
    coco = COCO(os.path.join(args.dsroot, "annotations", "instances_train2017.json"), origin_img_dir=os.path.join(args.dsroot, "train2017"))
    train_num = len(coco.imgs) // args.div
    coco.build(os.path.join(args.out, "train2017"), os.path.join(args.out, "annotations", "instances_train2017.json"), train_num)
    
    coco = COCO(os.path.join(args.dsroot, "annotations", "instances_val2017.json"), origin_img_dir=os.path.join(args.dsroot, "val2017"))
    val_num = len(coco.imgs)
    coco.build(os.path.join(args.out, "val2017"), os.path.join(args.out, "annotations", "instances_val2017.json"), val_num)  # 保存图片路径
